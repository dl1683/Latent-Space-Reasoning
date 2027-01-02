"""The living MCP server: four flat tools over one folder, and the stdio proxy an agent starts for them.

`atlas mcp` runs only the proxy half of this file: it finds or starts the folder's background process, proves who
it is talking to, and copies bytes. Importing this module and running the proxy use the standard library alone.
The tool half runs inside the background process (`atlas/daemon.py`) and imports the engine when first called.

Every answer is computed from one published bundle, so it describes exactly one generation of the index.
"""
from __future__ import annotations

import argparse, base64, contextlib, copy, functools, hashlib, itertools, json, math, os, re, socket, subprocess, sys, threading, time, unicodedata
from collections import Counter
from concurrent.futures import Future
from pathlib import Path
from typing import Any, Callable, Collection, Iterable, Iterator, Mapping, NamedTuple, Sequence

import atlas  # its submodules load on first use: the proxy never touches them
from . import _scope_open
from ._mcp_wire import AUTH_TIMEOUT_S, PROTOCOLS, RpcError, _encode_frame, _read_line, pump_stdio
from .traces import (_MEDIA_PTR, MAX_EVENT_UNITS, MediaRef, UnitRef, endpoint_key, make_ptr_id, parse_gen_cursor, video_moment,
                     video_span)

READY_TIMEOUT_S, PDF_WAIT_S = 15.0, 30.0
XLSX_TURN_S = 60.0  # for a thread that reads workbooks to be free; `PDF_WAIT_S` counts from then on
FIRST_INDEX_WAIT_S = 1.2  # a call is answered within 1.5 s: the rest is for waking up and writing the reply
FIRST_SYNC_WAIT_S = 4.0  # reopening an existing saved index gets room to finish its startup check
LOCK_HELD_EXIT = 3  # exit code of a daemon that found another one already serving the folder
MAX_TEXT_BYTES = 2_000_000  # the corpus scanner's own limit for a text file
MAP_BUDGET, CHANGES_BUDGET, MAX_QUERY_CHARS = 10_000, 16000, 2000  # bytes of one whole reply line; query characters
MAX_ID_BYTES = 128  # of a request id as it is written into the reply
LONGEST_ID = "0" * (MAX_ID_BYTES - 2)  # what a reply is measured with when its request id is not known
MAX_RELATIONS, MAX_LEADS = 3, 2  # witnessed and unverified relationships shown with one file
MAX_TERM_CHARS, MAX_REASON_CHARS = 40, 120  # per word of a cue; of the encoder's reason
MAX_TRIED, HEADER_ROOM, LEAST_RECORD = 256, 1500, 100  # records of one list tried for room; bytes the header leaves; of a record
MAX_OPEN_PAGES = 5  # of a PDF in one answer
MAX_OPEN_PARAGRAPHS, PARAGRAPHS_BUDGET = 12, 65_536  # of a Word file in one answer; bytes of the reply line they may make
MAX_REDLINES = 16  # tracked changes shown with one opened paragraph
MAX_OUTLINED = 8  # sheets of one workbook that are listed
MAX_EXTRA, MAX_WIDER = 256, 3  # a search looks at so many more passages, in so many further steps, if some are not certified
MAX_LINED_FILES, LEADING_FILES, LEADING_PDF_FILES = 10, 2, 4  # files told with their length; those that may show a second passage
MAX_BRIDGE_UNITS, KEPT_BRIDGES = 20_000, 3  # passages in an index whose bridges are looked for; bridges given up last
MAX_MEDIA_FOUND, MEDIA_CHARS = 3, 200  # pictures, sounds and pages told beside the hits, and characters of each
MAX_MOMENTS, MIN_MOMENT = 2, 0.15  # parts of videos told in a search of everything, and how well they must answer it
NEAR_BEST = 0.4  # of the best score: a part of a video that answers worse is not one of those in which it was measured
REFINE_WAIT_S, MAX_SEARCHED_ROWS = 4.0, 100_000  # for a closer look at the best of them; seconds of videos ranked for one search
MAX_BARRED_ROWS = 3600  # measured seconds of a video in which every part shows a secret, searched one by one for some that do not
MAX_SUBWINDOWS = 20  # parts of a longer part of a video that are named, each short enough to be shown
MAX_GAPS = 8  # parts of a recording without a transcript that are named
MEDIA_LOOKS = 3  # at the list of media for one search, while it keeps changing
MODALITIES = ("all", "text", "code", "config", "pdf", "image", "audio", "video")
_SUFFIXES = {
    "pdf": "pdf",
    "image": "png jpg jpeg gif webp bmp tif tiff svg heic",
    "audio": "mp3 wav m4a flac ogg opus aac",
    "video": "mp4 mov mkv webm avi m4v",
    "code": "py pyi ipynb js jsx mjs cjs ts tsx java kt kts scala go rs rb php c h cc cpp cxx hpp cs swift m mm r jl lua pl sh "
            "bash zsh ps1 bat cmd sql html css scss less vue svelte gradle tf proto graphql cmake dockerfile makefile",
    "config": "yaml yml json jsonc toml ini cfg xml"
}
_MODALITY = {suffix: kind for kind, names in _SUFFIXES.items() for suffix in names.split()}
_LANDMARK = re.compile(r"(?i)(readme|overview|architecture|design|index|main|summary|pyproject|package|contributing)\b")
_PTR = re.compile(r"p_[0-9a-f]{12}_(0|[1-9][0-9]{0,15})")
_LOCKFILE = re.compile(r"(?i)(?:.*/)?(?:[^/]*\.lock|package-lock\.json|pnpm-lock\.yaml|gradle\.lockfile)")
# A query that names one, or any file `*.lock`. Neither a call (`mutex.lock()`) nor a member of one (`x.locked`, `a.b.lock`) does.
_ASKS_FOR_LOCKFILE = re.compile(r"""(?ix) (?<![\w.-]) (?: package-lock(?:\.json)? | pnpm-lock(?:\.ya?ml)? | gradle\.lockfile | lock-?files? )
                                    (?![\w-]|\s*\() | (?<![^\s'"`(\[/\\*@]) [\w-]*\.lock (?![\w-]|\.\w|\s*\()""")
_YEAR = re.compile(r"(?:19|20)\d{2}")


def modality_of(source_id: str) -> str:
    return _MODALITY.get(re.split(r"[/.]", source_id.lower())[-1], "text")


# The guard loads the engine's rules, so nothing here may import it before a tool is called.
def _secret_ranges(raw: bytes, source_id: str) -> tuple[tuple[int, int], ...]:
    from ._open_guard import GUARD_VERSION

    try:
        return _judged(raw, source_id, GUARD_VERSION)
    except _Unjudged:
        return ((0, len(raw)),) if raw else ()


class _Unjudged(Exception):
    """A search for secrets failed. All of the file is protected this time, and as an exception it is not cached."""


@functools.lru_cache(8)
def _judged(raw: bytes, source_id: str, _rules: str) -> tuple[tuple[int, int], ...]:
    """What is protected in exactly these bytes, by the rules of that version."""
    from ._open_guard import guard_document

    if (found := guard_document(raw, source_id=source_id)).failed:
        raise _Unjudged
    return found.secrets


@functools.lru_cache(1 << 16)  # a search of one kind of file asks this of every file
def _is_secret_path(source_id: str) -> bool:
    from ._open_guard import is_secret_path

    return is_secret_path(source_id)


def _safe(text: str, source_id: str = "") -> str:
    """An excerpt as it may be shown."""
    from ._open_guard import redact_text_for_delivery

    return redact_text_for_delivery(text, source_id=source_id)


# ---------------------------------------------------------------------- client side: standard library only
Place = NamedTuple("Place", [("root", Path), ("index", Path)])


def _process_id(text: str) -> int:
    if not (text.isascii() and text.isdigit() and len(text) <= 10 and int(text) > 0):
        raise argparse.ArgumentTypeError(f"not a process id (a positive whole number): {text[:40]!r}")
    return int(text)


def parse_place(prog: str, argv: Sequence[str], *, options: bool = False) -> tuple[Place, argparse.Namespace]:
    parser = argparse.ArgumentParser(prog=f"atlas {prog}")
    parser.add_argument("dir", nargs="?", default=".", help="folder to index (default: the current one)")
    parser.add_argument("--dir", dest="dir_option", metavar="DIR", help=argparse.SUPPRESS)
    parser.add_argument("--index", metavar="PATH", help="where the index is kept (default: DIR/.atlas)")
    if prog == "stop":
        parser.add_argument("--expected-pid", metavar="PID", type=_process_id,
                            help="stop the background process only if it is process PID; otherwise change nothing and fail")
    if options:
        parser.add_argument("--containers", action=argparse.BooleanOptionalAction, default=None,
                            help="index PDF, Word and Excel files (default: yes for a new index)")
        parser.add_argument("--encoder", choices=("hash", "onnx", "bge"),
                            help="default: hash, which needs no model file; bge is another name for onnx")
        parser.add_argument("--onnx-model", metavar="PATH", type=_model_path, help="local BGE ONNX model, for search by meaning")
        parser.add_argument("--nli", action=argparse.BooleanOptionalAction, default=None,
                            help="score similar passages with a local NLI model, for leads on contradictions (default: only if "
                                 "ATLAS_ENABLE_NLI is 1)")
        parser.add_argument("--poll-s", type=float, default=5.0, help="seconds between checks while files change")
        parser.add_argument("--reconcile-every", type=int, default=20, help="re-read every file each N checks")
    args = parser.parse_args(argv)
    root = Path(args.dir_option or args.dir).resolve()
    if not root.is_dir():
        parser.error(f"not a folder: {args.dir_option or args.dir}")
    index = Path(args.index).resolve() if args.index else root / ".atlas"
    if root.is_relative_to(index):
        parser.error("--index must not be the folder itself or contain it")
    if options:
        if args.encoder == "bge" or args.onnx_model and args.encoder is None:
            args.encoder = "onnx"  # naming the model is asking for it
        if (args.encoder == "onnx") != bool(args.onnx_model):
            parser.error("--encoder onnx (or bge) and --onnx-model PATH go together")
        if not args.poll_s > 0 or args.reconcile_every < 1:
            parser.error("--poll-s and --reconcile-every must be positive")
    return Place(root, index), args


def read_descriptor(index: Path) -> dict[str, Any] | None:
    try:
        doc = json.loads((index / "daemon.json").read_bytes())
        return doc if isinstance(doc, dict) and doc.get("schema") == "atlas.daemon.v1" else None
    except (OSError, ValueError):
        return None


def connect_daemon(place: Place, op: str = "mcp", doc: Mapping[str, Any] | None = None,
                   **asked: Any) -> tuple[socket.socket, dict[str, Any]] | None:
    """An authenticated connection for `op` (`mcp`, `status`, `stop` or `stop_if`) and the daemon's hello, else None.
    `doc` is a descriptor the caller has already read, and `asked` is sent along with `op`.

    The process id is never consulted. The token shows the daemon who we are. The instance id it must send back is
    known only from the owner-readable descriptor, so another program on a reused port cannot pass for it."""
    doc, sock = doc or read_descriptor(place.index), None
    try:
        sock = socket.create_connection(("127.0.0.1", int(doc["port"])), timeout=AUTH_TIMEOUT_S)
        sock.sendall(json.dumps({**asked, "auth": doc["bearer_token"], "op": op}).encode() + b"\n")
        hello = json.loads(_read_line(sock, 1 << 16, time.monotonic() + AUTH_TIMEOUT_S) or b"null")
        same = lambda a, b: os.path.normcase(str(a)) == os.path.normcase(str(b))
        if hello["auth"] == "ok" and hello["instance_id"] == doc["instance_id"] and same(
                hello["corpus_root"], place.root) and same(hello["index_dir"], place.index):
            if op != "mcp":
                sock.close()  # the hello is the whole answer
            return sock, hello
    except (OSError, ValueError, TypeError, KeyError):
        pass
    if sock is not None:
        sock.close()


MODEL_PATHS = ("ATLAS_BGE_ONNX", "ATLAS_NLI_MODEL_DIR")  # environment variables that name a local model


def absolute_model_paths() -> dict[str, str]:
    """The model paths set in this environment, in full: the processes that read them run in another folder."""
    from ._moonshine import PATH_ENVS

    return {name: _in_full(path) for name in (*MODEL_PATHS, *PATH_ENVS) if (path := os.environ.get(name))}


def _in_full(path: str) -> str:
    """`path` for a process that runs in another folder. A `..` stays: without it nobody could tell any more that the folder
    before it is a link to another computer."""
    from ._moonshine import is_network_path

    path = os.path.expanduser(path)
    return path if is_network_path(path) else str(Path.cwd() / path)


def _model_path(path: str) -> str:
    """The argument of --onnx-model in full; refused, before anything looks at it, if it leads to another computer."""
    from ._moonshine import _local_path

    try:
        _local_path(path := _in_full(path))
    except OSError as exc:
        raise argparse.ArgumentTypeError(f"{exc}, but a model must be on this one") from None
    return path


def require_model(prog: str, args: argparse.Namespace) -> None:
    """End the command if there is no file at --onnx-model, before anything is started or written down for later starts."""
    from ._moonshine import _local_path

    if args.onnx_model and not _local_path(args.onnx_model).is_file():
        print(f"atlas {prog}: error: --onnx-model: ONNX model not found: {args.onnx_model}. Pass the path of a BGE .onnx file, or "
              "leave out --onnx-model and --encoder.", file=sys.stderr)
        raise SystemExit(2)


def daemon_options(args: argparse.Namespace) -> list[str]:
    """What was read by `parse_place(options=True)`, as arguments for the background process."""
    options = [f"--{k.replace('_', '-')}={v}" for k in ("poll_s", "reconcile_every", "encoder", "onnx_model")
               if (v := getattr(args, k)) is not None]
    return options + [f"--{'' if on else 'no-'}{name}" for name in ("nli", "containers") if (on := getattr(args, name)) is not None]


def _spawn(place: Place, options: Sequence[str]) -> subprocess.Popen:
    """Start the background process with no console, no inherited handles and no shell."""
    env = {**os.environ, **absolute_model_paths(), "CUDA_VISIBLE_DEVICES": "-1"}
    package_home = Path(__file__).resolve().parents[1]
    if package_home.name not in ("site-packages", "dist-packages"):  # a source checkout: `-P` alone would lose it
        env["PYTHONPATH"] = os.pathsep.join(filter(None, (str(package_home), env.get("PYTHONPATH"))))
    how = {"start_new_session": True} if os.name != "nt" else {
        "creationflags": subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.DETACHED_PROCESS,
        "startupinfo": subprocess.STARTUPINFO(dwFlags=subprocess.STARTF_USESHOWWINDOW, wShowWindow=subprocess.SW_HIDE)}
    return subprocess.Popen(
        [sys.executable, "-B", "-P", "-m", "atlas.entrypoint", "daemon", "--dir", str(place.root),
         "--index", str(place.index), *options],
        stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, close_fds=True, env=env,
        cwd=place.index.anchor, **how)


def ensure_daemon(place: Place, op: str = "mcp", options: Sequence[str] = ()) -> tuple[socket.socket, dict[str, Any]]:
    """Connect to the folder's daemon, starting one if none answers. Of several started at once, one wins the
    folder's lock and the others exit, so every caller ends up connected to the winner."""
    deadline, child = time.monotonic() + READY_TIMEOUT_S, None
    while True:
        link = connect_daemon(place, op)
        if link is not None:
            return link
        code = None if child is None else child.poll()
        if code not in (None, 0, LOCK_HELD_EXIT):
            raise ConnectionError(f"the background process stopped with exit code {code}. Run "
                                    f'`atlas daemon --dir "{place.root}"` to see why')
        if time.monotonic() >= deadline:
            raise ConnectionError(f"the background process was not ready within {READY_TIMEOUT_S:.0f} seconds")
        if child is None or code is not None:  # none yet, or it lost to a daemon that is just closing
            child = _spawn(place, options)
        time.sleep(0.1)


def cmd_mcp(argv: list[str]) -> int:
    wire = os.dup(1)  # the protocol owns the real stdout; anything else printed here goes to stderr
    os.dup2(2, 1)
    sys.stdout = sys.stderr
    place, args = parse_place("mcp", argv, options=True)
    require_model("mcp", args)
    chosen = any(v is not None for v in (args.encoder, args.containers, args.nli))
    try:
        if chosen and connect_daemon(place, "status"):
            print("atlas mcp: already running with the options it was started with. To change them, run `atlas stop` first.", file=sys.stderr)
        sock, _ = ensure_daemon(place, options=daemon_options(args))
    except OSError as exc:
        print(f"atlas mcp: {exc}", file=sys.stderr)
        return 1
    with os.fdopen(wire, "wb") as out:
        return pump_stdio(sock, out)


# ---------------------------------------------------------------------- tools: run inside the daemon
LOST_TERMS = " `terms_found_nowhere` lists missing lexical terms. Other terms or semantic similarity can still produce hits."
HINTS = {  # what to do next, where that is not to correct the arguments and the error does not say so itself
    "stale_source": "the file changed after it was indexed; retry atlas_map in a few seconds",
    "secret_refused": "this is withheld on purpose; do not retry",
    "source_unavailable": "the file cannot be read right now; retry shortly or use another pointer",
    "verification_failed": "do not cite this pointer; call atlas_map again",
    "internal_error": "retry once; if it fails again, read the files directly",
    "stale_generation": "call atlas_map again",
    "invalid_pointer": "Call atlas_map again. Copy the complete ptr_id from hits[].spans[] or media.found[]. Do not construct it from a "
                       "file path, locator, line range or shortened ID.",
    "refresh_incomplete": "Retry atlas_changes with the same `since` cursor. The folder check has not completed.",
    "stale_cursor": "the index changed while this was being read, so nothing was returned; call atlas_map again",
    "invalid_unit_count": "pass 1 to 20 different ptr_ids in `pointers`, and at least 2 for kind=\"conflict\"",
    "invalid_summary": "kind=\"note\" needs a `summary` of up to 300 characters",
    "unverified": "nothing was recorded: open every pointer into `unopened` with atlas_open in this session, p_... ones without render, then retry",
    "busy": "the index is being updated and nothing was recorded; retry shortly",
    "reply_too_large": "ask for less: a smaller k, or fewer paths",
    "text_too_long": "shorten `summary` to at most 300 characters",
    "stale_media_pointer": "the file changed or is gone; call atlas_map again",
    "media_changed": "a picture, sound or video changed while this was being read; send the same call again",
    "visual_input_malformed": "this file cannot be shown; it may be damaged",
    "visual_input_too_large": "this file is too large to be shown",
    "visual_video_too_large": "the video container exceeds 512 MiB. Use a smaller local video or external extraction; repeating this open cannot help",
    "visual_memory_budget_exceeded": "the worker memory limit was reached or could not be verified. Open the same ptr_id without render; do not "
                                     "repeat this render",
    "visual_decoder_memory_limit": "decoded frames exceed the memory limit. Open the same ptr_id without render, or use a copy of lower resolution "
                                   "or bit depth",
    "visual_payload_too_large": "this picture is too detailed to be sent; for a PDF page retry with a smaller dpi",
    "visual_busy": "other pictures are being made; retry shortly",
    "visual_uninspected_pixels": "nothing has checked all of this picture for credentials yet. Retry later, or pass "
                                 "allow_uninspected_visual=true to see it anyway",
    "visual_unsupported_type": "render=true shows only PNG, JPEG and WebP images, PDF pages and parts of videos (mptr:...#video:t=<start>..<end>)",
    "visual_interval_too_long": "at most 15 seconds of a video are shown at once: open the same ptr_id without render, which names the measured "
                                "parts of it that can be shown",
    "visual_decode_limit": "too much of the video before this part would have to be decoded to show it; open the same ptr_id without render",
    "visual_no_frames": "no picture of the video begins in this part; use a longer one from atlas_map",
    "visual_unavailable": "video decoding is not installed here; docs/MCP_SETUP.md says how to add it. Open the same ptr_id without render",
    "semantic_unsupported_type": "verify_semantic=true reads the notes and links of a PDF page",
    "semantic_not_read": "the notes and links of this page were not read yet, or are not kept any more, so there may be some; retry "
                         "later, or look at the page with render=true",
}
VIDEO_HINTS = {  # the same for a video, where it differs
    "visual_input_too_large": "the video frame exceeds the supported pixel bounds. Open the same ptr_id without render",
    "visual_input_malformed": "sheet construction failed; the video may be damaged. Open the same ptr_id without render",
}
TRACE_HINTS = {  # the same for `atlas_trace` alone, which takes only exact ids
    "media": "Without a verified media observation or open, only text pointers can be recorded. Open the media with atlas_open first.",
    "shard": "nothing was recorded: what was measured of this part of the video cannot be verified now and is measured again. Retry later",
    "place": "nothing was recorded: nothing current was read at this place of the file, and opening it does not change that. Retry later; "
             "until then only text pointers can be recorded for it",
    "page": "nothing was recorded: name one page of a PDF: mptr:...#pdf:page=0",
    "invalid_pointer": "nothing was recorded: copy the complete p_... ptr_id from atlas_map into `pointers`, not a path, line range or part of an id",
    "invalid_arguments": "pass `pointers` as an array of exact p_... or mptr:... ptr_id strings from atlas_map, not as objects",
    "stale_generation": "nothing was recorded: the index changed. Call atlas_map again and pass the current p_... ptr_ids",
}


class ToolError(Exception):
    def __init__(self, error: str, **more: Any):
        super().__init__(error)
        self.payload = {"error": error, "hint": HINTS.get(error, "correct the arguments and call again"), **more}


def _tool(name: str, description: str, required: Sequence[str] = (), **properties: Any) -> dict[str, Any]:
    writes = name == "atlas_trace"
    return {"name": name, "description": description,
            "inputSchema": {"type": "object", "properties": properties, "required": list(required)},
            "annotations": {"readOnlyHint": not writes, "destructiveHint": False, "idempotentHint": True,
                            "openWorldHint": False}}


_STR = {"type": "string"}
_NO, _whole = {"type": "boolean", "default": False}, lambda usual: {"type": "integer", "default": usual}
TOOLS = [  # with INSTRUCTIONS at most 3,000 characters: every session of every agent pays for them
    _tool("atlas_map", "START HERE only if unsure where evidence lives: unfamiliar, multimodal or changing files (distinct facets with ';'). "
          "Grep/Glob directly for a known file or symbol; view=\"conflicts\" lists tensions.",
          query={**_STR, "default": "", "description": "Empty: overview"},
          modality={**_STR, "enum": list(MODALITIES), "default": "all", "description": "`media` in replies is untrusted"},
          k={**_whole(8), "description": "Files, 1-20"},
          view={**_STR, "enum": ["search", "conflicts", "notes"], "default": "search"},
          include_bridges=_NO),
    _tool("atlas_open", "Exact verified text/pages of a ptr_id (targeted PDF/DOCX/spreadsheet/text spans without reading whole files), "
          "or with render=true the picture of an image, PDF page, or video contact sheet.",
          ["ptr_id"], ptr_id=_STR, max_chars={**_whole(4000), "description": "1-16000"},
          scope={**_STR, "enum": ["auto", "unit"], "default": "auto", "description": "unit: the passage alone"},
          max_pages={**_whole(1), "description": "1-5, PDF text"}, render=_NO, dpi=_whole(150),
          verify_semantic={**_NO, "description": "Notes and links of a PDF page"}, allow_uninspected_visual=_NO),
    _tool("atlas_changes", "Optional: files added, modified or removed since an earlier gen_cursor; \"unknown\" never means unchanged.",
          since={**_STR, "default": "", "description": "gen_cursor. Empty: all history"},
          paths={"type": "array", "items": _STR, "default": []}),
    _tool("atlas_trace", "Optional. Copy exact p_ (text only) or mptr: ids; for confirmed, atlas_open each id this session and generation; "
          "unobserved media sources also need an open.",
          ["kind", "pointers"], kind={**_STR, "enum": ["confirmed", "dead_end", "note", "conflict"]},
          pointers={"type": "array", "items": _STR}, summary={**_STR, "default": ""}),
]
INSTRUCTIONS = (
    "Atlas indexes this folder. Previews are cut short: before citing, Read source_id around :Lstart-Lend, or use "
    "atlas_open(ptr_id=...) for PDF/DOCX/XLSX, images, and video. Open both sides of a conflict first. On error, follow `hint`.")


def _result(payload: Mapping[str, Any], *, is_error: bool = False) -> dict[str, Any]:
    text = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    return {"content": [{"type": "text", "text": text}], "isError": is_error}


class Pictured(NamedTuple):
    """An answer with a picture: what is said about it, and the PNG."""
    about: dict[str, Any]
    png: bytes


def _result_blocks(answer: Pictured) -> dict[str, Any]:
    out = _result(answer.about)
    out["content"].append({"type": "image", "data": base64.b64encode(answer.png).decode("ascii"), "mimeType": "image/png"})
    return out


def _reply(rid: Any, **body: Any) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "id": rid, **body}


def _excess(payload: Mapping[str, Any], budget: int, rid: Any) -> int:
    """How many bytes the reply line to request `rid`, newline included, is over `budget`; not positive when it fits."""
    return len(_encode_frame(_reply(rid, result=_result(payload)))) + 1 - budget


def _wire_bytes(value: Any) -> int:
    """What `value` adds to a reply, where it is JSON inside a JSON string."""
    return len(json.dumps(json.dumps(value, ensure_ascii=False, separators=(",", ":")))) - 2


def _cut_to_fit(error: Mapping[str, Any], rid: Any) -> dict[str, Any]:
    """An error answer whose longest text or list is halved until its reply line is within the limit of a map."""
    out = dict(error)
    while _excess(out, MAP_BUDGET, rid) > 0:
        long = [k for k, v in out.items() if k != "error" and isinstance(v, (str, list)) and len(v) > isinstance(v, str)]
        if not long:
            return {"error": out["error"], "truncated": True}
        value = out[key := max(long, key=lambda k: _wire_bytes(out[k]))]
        out[key] = value[:len(value) // 2 - 1] + "\u2026" if isinstance(value, str) else value[:len(value) // 2]
        out["truncated"] = True
    return out


def _args(args: Any, name: str) -> dict[str, Any]:
    """Arguments of one tool with defaults filled in; whole-number floats and a lone string for a list are accepted."""
    schema, out = next(t["inputSchema"] for t in TOOLS if t["name"] == name), {}
    args = {k: v for k, v in args.items() if v is not None} if isinstance(args, dict) else {"": None}
    if name == "atlas_open" and "pointer" in args:  # its former name
        args = {"ptr_id": args.pop("pointer"), **args}
    if args.keys() - schema["properties"].keys() or set(schema["required"]) - args.keys():
        raise ToolError("invalid_arguments", allowed=sorted(schema["properties"]), required=schema["required"])
    for key, spec in schema["properties"].items():
        value = args.get(key, spec.get("default"))
        if spec["type"] == "integer" and isinstance(value, float) and value.is_integer():
            value = int(value)
        value = [value] if spec["type"] == "array" and isinstance(value, str) else value
        kind = {"string": str, "integer": int, "boolean": bool, "array": list}[spec["type"]]
        if type(value) is not kind or value not in spec.get("enum", [value]) or (
                kind is list and not all(isinstance(v, str) for v in value)):
            more = {"hint": TRACE_HINTS["invalid_arguments"]} if key == "pointers" else {}
            raise ToolError("invalid_arguments", argument=key, expected=spec.get("enum", spec["type"]), **more)
        out[key] = value
    return out


def _resolve(bundle: Any, pointer: str) -> Any:
    """The snapshot record behind an active ptr_id. Its number is the unit id, so an id stays valid for exactly as
    long as its generation is the current one, also across a restart of the daemon."""
    match = _PTR.fullmatch(pointer)
    if match is None:
        raise ToolError("invalid_pointer")
    uid = int(match[1])
    if pointer != make_ptr_id(bundle.cursor, uid):
        raise ToolError("stale_generation", current_cursor=bundle.cursor, hint="call atlas_map again")
    if uid not in bundle.pin.active_set:
        raise ToolError("invalid_pointer")
    return bundle.pin.pointers[uid]


def _require_current(daemon: Any, bundle: Any, *, media: bool = False, records: bool = False, stats: Any = None, cited: Any = ()) -> Any:
    """The last step before an answer is released: refuse it if a newer generation was published meanwhile, or if the
    index was replaced by another process and has still to be checked against the folder (no cursor is current then). An
    answer that tells of `media` is refused too if their list changed: that makes no new generation. So is one of `records` that
    cite media, if what was read of any was replaced or `Daemon.vouched` leaves one out by now; and one that `cited` a media file
    which does not look as in `stats`, the `Daemon.stats` that the answer began with. Returns what is served."""
    now = daemon.current_bundle(0)
    if now is None or (now.cursor, now.generation) != (bundle.cursor, bundle.generation):
        raise ToolError("stale_generation", current_cursor=now and now.cursor, hint="call atlas_map again")
    if media and _media_rev(now) != _media_rev(bundle) or (
            records and now.media_obs is not bundle.media_obs and bundle.traces.media_endpoints()):
        raise ToolError("media_changed")
    told = lambda b: (b.traces.agent_notes, b.traces.conflict_trails)
    if records and told(daemon.vouched(bundle)) != told(bundle) or any(daemon.stats.get(s) != stats.get(s) for s in cited):
        raise ToolError("stale_cursor", current_cursor=now.cursor)  # a file changed, but is not digested yet
    return now


def _media_rev(bundle: Any) -> int | None:
    return bundle.media_census and bundle.media_census.media_rev


def _where(p: Any) -> str:
    return p.source_id + (f"#{p.locator}" if atlas.snapshot.is_derived_pointer(p) else
                          f":L{p.line_start}-L{p.line_end}" if p.line_start else f":bytes={p.byte_start}-{p.byte_end}")


def _open_identity(p: Any, file_sha256: str) -> tuple[Any, ...]:
    return (p.source_id, getattr(p, "byte_start", None), getattr(p, "byte_end", None), getattr(p, "locator", None),
            getattr(p, "utf8_start", None), getattr(p, "utf8_end", None), file_sha256, getattr(p, "file_sha256", None),
            getattr(p, "sha256", None), getattr(p, "derived_span_sha256", None), getattr(p, "extractor_spec_sha256", None))


def _is_same(now: Any, q: Any, file_sha256: str) -> bool:
    """Whether what is served `now` has under the number of the passage `q` exactly that passage of that file."""
    try:
        current = now.pin.pointers[q.unit_id]
        file_now = now.pin.source_obs[current.source_id]["content_sha256"]
        return q.unit_id in now.pin.active_set and current.unit_id == q.unit_id and file_now is not None and (
            _open_identity(current, file_now) == _open_identity(q, file_sha256))
    except (AttributeError, LookupError, TypeError):
        return False


def _unit_ref(bundle: Any, p: Any) -> UnitRef:
    entry = bundle.pin.source_obs[p.source_id]
    return UnitRef(p.source_id, int(p.unit_id), entry["occurrence_id"], atlas.snapshot.pointer_content_sha256(p),
                   entry["content_sha256"], entry.get("extractor_spec_sha256", ""))


def _entry(bundle: Any, p: Any, **more: Any) -> dict[str, Any]:
    return {"ptr_id": make_ptr_id(bundle.cursor, p.unit_id), "locator": _where(p), **more}


def _preview(bundle: Any, p: Any) -> dict[str, str]:
    text = bundle.previews.get(int(p.unit_id))  # made while indexing: a map never reads a file
    return {"preview": _safe(text, p.source_id)} if text else {}


def _guarded_raw_previews(daemon: Any, bundle: Any, pointers: Sequence[Any], byte_limit: int, *,
                          deadline: float | None = None, out: dict[int, str] | None = None,
                          out_lock: threading.Lock | None = None) -> dict[int, str]:
    """Guard selected raw passages against their exact current files. Nothing here is certified or saved: only excerpts of files
    that were judged whole, and have nothing that is protected, are kept in memory for the next search."""
    from . import _open_guard, daemon as daemon_module

    out = {} if out is None else out
    out_lock = threading.Lock() if out_lock is None else out_lock
    grouped = {}
    for p in pointers:
        sid = p.source_id
        if sid in grouped:
            grouped[sid].append(p)
        elif sid in bundle.deferred_previews and len(grouped) < daemon_module.MAP_PREVIEW_FILES:
            grouped[sid] = [p]

    def changed(sid: str) -> None:
        daemon.excerpts.forget(sid)
        daemon.suspect(sid)

    for sid, units in grouped.items():
        if deadline is not None and time.monotonic() >= deadline:
            break
        if byte_limit <= 0 or _is_secret_path(sid) or atlas.snapshot.is_withheld_path(sid):
            continue
        try:
            try:
                if (daemon.root / sid).stat().st_size > byte_limit:
                    continue
            except FileNotFoundError:
                changed(sid)
                continue
            expected = (bundle.pin.source_obs.get(sid) or {}).get("content_sha256")

            def read() -> tuple[Any, Any]:
                nonlocal byte_limit
                if deadline is not None and time.monotonic() >= deadline:
                    return None, None
                try:
                    raw = atlas.chunk._read_scanned_file(daemon.root / sid, daemon.root, (daemon.index,), byte_limit, container=False)
                except BaseException:
                    byte_limit = 0  # any indeterminate post-read failure may already have consumed bytes
                    raise
                if isinstance(raw, bytes):
                    byte_limit = max(0, byte_limit - len(raw))
                return raw if isinstance(raw, bytes) else None, (
                    hashlib.sha256(raw).hexdigest() if isinstance(raw, bytes) else None)

            raw = _as_indexed(daemon, sid, expected, read, changed)
            if raw is None:
                continue
            raw.decode("utf-8")
            for p in units:
                if atlas.snapshot.is_derived_pointer(p) or hashlib.sha256(raw[p.byte_start:p.byte_end]).hexdigest() != p.sha256:
                    raise ValueError("span_sha256_mismatch")
            keys = {int(p.unit_id): (bundle.cursor, sid, expected, int(p.unit_id), p.byte_start, p.byte_end, p.sha256,
                                     _open_guard.GUARD_VERSION, daemon_module.PREVIEW_CHARS) for p in units}
            completed = {uid: kept for uid, key in keys.items() if (kept := daemon.excerpts.get(key)) is not None}
            keep = {}
            if units := [p for p in units if int(p.unit_id) not in completed]:
                raw_units = [atlas.chunk.RawUnit(sid, p.source_version, p.byte_start, p.byte_end, p.sha256,
                                                 raw[p.byte_start:p.byte_end].decode("utf-8"), p.line_start, p.line_end) for p in units]
                judged, nothing_protected = _open_guard._raw_previews(raw, raw_units, source_id=sid, preview_chars=daemon_module.PREVIEW_CHARS,
                                                                      scope_chars=daemon_module.SCOPE_CHARS)
                if judged.failed:
                    continue
                for p, excerpt, clean in zip(units, judged.shown, judged.clean, strict=True):
                    excerpt = _safe(excerpt, sid)
                    if any(c.isalnum() for c in excerpt.replace("[REDACTED]", "")):
                        completed[int(p.unit_id)] = excerpt
                        if nothing_protected and clean == "1":
                            keep[keys[int(p.unit_id)]] = excerpt
            with out_lock:
                out.update(completed)
            daemon.keep_excerpts(bundle.cursor, keep)
        except (OSError, UnicodeError, ValueError, ToolError):
            continue
        except Exception:  # noqa: BLE001 - an optional excerpt never displaces the safe pointer-and-cue answer
            continue
    return out


def _fill_deferred_previews(daemon: Any, bundle: Any, body: dict[str, Any], rid: Any) -> None:
    """Fill at most three ranked sources' missing raw previews in one bounded, unqueued worker."""
    if not body.get("hits") or not getattr(bundle, "deferred_previews", ()):
        return
    from . import daemon as daemon_module, ram_guard

    deadline, pointers, sources = time.monotonic() + daemon_module.MAP_PREVIEW_WAIT_S, [], set()
    for hit in body["hits"]:
        sid = hit["source_id"]
        if sid in sources or sid not in bundle.deferred_previews or _is_secret_path(sid) or atlas.snapshot.is_withheld_path(sid):
            continue
        try:
            selected = [_resolve(bundle, span["ptr_id"]) for span in hit["spans"]
                        if int(span["ptr_id"].rpartition("_")[2]) not in bundle.previews]
        except (ToolError, ValueError):
            continue
        selected = [p for p in selected if p.source_id == sid and not atlas.snapshot.is_derived_pointer(p)]
        if selected:
            sources.add(sid)
            pointers.extend(selected)
        if len(sources) == daemon_module.MAP_PREVIEW_FILES:
            break
    if not pointers:
        return
    try:
        ram_guard.admit_host_ram_allocation(daemon_module.MAP_PREVIEW_RAM, "on-demand map previews")
        rss = daemon_module._own_rss()
        if rss is None or rss + daemon_module.MAP_PREVIEW_RAM >= 2 * 2**30:
            return
    except (OSError, RuntimeError, ValueError):
        return
    if not daemon.map_preview_slot.acquire(blocking=False):
        return
    job, made, made_lock = Future(), {}, threading.Lock()

    def work() -> None:
        try:
            _guarded_raw_previews(daemon, bundle, pointers, daemon_module.MAP_PREVIEW_BYTES,
                                  deadline=deadline, out=made, out_lock=made_lock)
        except BaseException as exc:  # the request treats every optional-worker failure as no enrichment
            job.set_exception(exc)
        else:
            job.set_result(None)

    try:
        if daemon._map_preview_thread is not None and daemon._map_preview_thread.is_alive():
            return
        worker = threading.Thread(target=work, name="atlas-map-previews", daemon=True)
        daemon._map_preview_thread = worker
        worker.start()
    except Exception:
        daemon._map_preview_thread = None
        return
    finally:
        daemon.map_preview_slot.release()
    try:
        job.result(max(0.0, deadline - time.monotonic()))
    except Exception:  # noqa: BLE001 - a timeout still returns every source completed before it
        pass
    with made_lock:
        completed = dict(made)
    for hit in body["hits"]:
        for span in hit["spans"]:
            uid = int(span["ptr_id"].rpartition("_")[2])
            if uid in completed:
                span["preview"] = _safe(completed[uid], hit["source_id"])
                cues = [cue for cue in span.get("cue", "").split("; ") if cue and not cue.startswith("about: ")]
                if cues:
                    span["cue"] = "; ".join(cues)
                else:
                    span.pop("cue", None)

class _Block(NamedTuple):
    """A block of rows of a workbook, as the index has it."""
    sheet: int
    first: int
    last: int
    head: int  # its first passage, the only one that can hold the name of the sheet
    lead: int | None  # its first passage that can be opened, None if there is no such


def _is_workbook(p: Any) -> bool:
    return atlas.snapshot.is_derived_pointer(p) and p.locator.startswith("xlsx:")


def _blocks(bundle: Any, sid: str) -> list[_Block]:
    """The blocks of a workbook in order, from the index alone. A passage in which something is protected is no way in; one that
    was not judged yet is: opening it judges it."""
    found: list[_Block] = []
    at = None
    for u in map(int, bundle.pin._generation.source_to_units.get(sid, ())):
        locator, lead = bundle.pin.pointers[u].locator, u if u in bundle.clean_units or u not in bundle.previews else None
        if locator != at:
            at = locator
            found.append(_Block(*atlas.extract.parse_xlsx_locator(locator), u, lead))
        elif found[-1].lead is None and lead is not None:
            found[-1] = found[-1]._replace(lead=lead)
    return found


def _sheet_name(bundle: Any, block: _Block) -> dict[str, str]:
    """The name of a block's sheet, read from what may be shown of its first passage. Nothing if that does not have all of it."""
    from ._xlsx import shown_header

    text = bundle.previews.get(block.head)
    shown = shown_header(_safe(text, bundle.pin.pointers[block.head].source_id)) if text else None
    return {"sheet_name": shown[1]} if shown and shown[0] == block.sheet else {}


def _lead(bundle: Any, blocks: Iterable[_Block]) -> str | None:
    """The pointer of the first of `blocks` that can be opened."""
    return next((make_ptr_id(bundle.cursor, b.lead) for b in blocks if b.lead is not None), None)


def _add_sheets(bundle: Any, group: dict[str, Any], passages: Sequence[Any]) -> None:
    """Say in a search hit of a workbook which sheet and rows each passage is in, and which sheets there are: those with rows
    first, and of one without any only its number, since the index knows no more. They are counted as `_sheets_around` does."""
    sheets = {n: list(blocks) for n, blocks in itertools.groupby(_blocks(bundle, group["source_id"]), lambda b: b.sheet)}
    for p, span in zip(passages, group["spans"], strict=True):
        n, first, last = atlas.extract.parse_xlsx_locator(p.locator)
        span |= {"sheet_index": n, **_sheet_name(bundle, sheets[n][0]), "row_range": [first, last]}
    count = bundle.pin.source_obs[group["source_id"]].get("sheet_count") or max(sheets) + 1
    listed = sorted(itertools.islice(itertools.chain(sheets, (n for n in range(count) if n not in sheets)), MAX_OUTLINED))
    group["sheet_outline"] = [
        {"sheet_index": n, **_sheet_name(bundle, blocks[0]), "row_range": [blocks[0].first, blocks[-1].last],
         **({"ptr_id": ptr_id} if (ptr_id := _lead(bundle, blocks)) else {})} if (blocks := sheets.get(n)) else
        {"sheet_index": n, "row_range": None} for n in listed]
    group |= {"sheet_count": count, "populated_sheets": len(sheets)}
    if count > len(listed):
        group["sheets_omitted"] = count - len(listed)


def _sheets_around(bundle: Any, p: Any, sheets: Sequence[Any]) -> dict[str, Any]:
    """Where in its workbook the opened passage is, and where to go from there. `sheets` are all tabs, as the file just read has
    them. Navigation passes over blocks of which nothing can be opened, and counts those right before and after this one."""
    here, first, last = atlas.extract.parse_xlsx_locator(p.locator)
    blocks, of = _blocks(bundle, p.source_id), {}
    for block in blocks:
        of.setdefault(block.sheet, []).append(block)
    beside = of.get(here, [])
    before, after = [b for b in beside if b.last < first][::-1], [b for b in beside if b.first > last]
    passed = {name: n for name, some in (("previous", before), ("next", after)) if (
        n := sum(1 for _ in itertools.takewhile(lambda b: b.lead is None, some)))}
    nav = {"previous_block_ptr_id": _lead(bundle, before), "next_block_ptr_id": _lead(bundle, after),
           "first_block_ptr_id": _lead(bundle, beside),
           "previous_sheet_ptr_id": next(filter(None, (_lead(bundle, of[n]) for n in sorted(of, reverse=True) if n < here)), None),
           "next_sheet_ptr_id": next(filter(None, (_lead(bundle, of[n]) for n in sorted(of) if n > here)), None),
           **({"withheld_blocks_passed": passed} if passed else {})}
    told = lambda sheet: {"sheet_index": sheet.index, **({"sheet_name": sheet.name} if sheet.name is not None else {})}
    begin = max(0, min(here - MAX_OUTLINED // 2, len(sheets) - MAX_OUTLINED))  # those around this one
    outline = [{**told(sheet), "row_range": list(sheet.rows) if sheet.rows else None, **{name: value for name, value, usual in (
        ("visibility", sheet.visibility, "visible"), ("kind", sheet.kind, "worksheet"),
        ("ptr_id", _lead(bundle, of.get(sheet.index, ())), None)) if value != usual}}
        for sheet in sheets[begin:begin + MAX_OUTLINED]]
    return {**told(sheets[here]), "visibility": sheets[here].visibility, "row_range": [first, last], "sheet_nav": nav,
            "sheet_outline": outline, "sheet_count": len(sheets),
            **({"sheets_omitted": len(sheets) - len(outline)} if len(sheets) > len(outline) else {})}


# What each kind of relationship is called for the source at either end of it; None: not worth telling there.
_RELATIONS = {"explicit_supersession": ("supersedes", "superseded_by"), "ast_deprecation_witness": ("deprecated_call", None),
              "ooxml_track_changes": ("track_changes", None), "explicit_reference": ("references", None),
              "nli_contradiction": ("possible_contradiction", "possible_contradiction"),
              "ast_signature_mismatch": ("possible_signature_mismatch", None)}
_RANK = {kind: n for n, kind in enumerate(_RELATIONS)}
_NOT_A_CONFLICT = ("explicit_reference", "nli_entailment")


def _edges(bundle: Any, channel: str, source_ids: Sequence[str] | None = None) -> list[dict[str, Any]]:
    """Relationships of one channel, only those whose files at both ends are indexed exactly as they were read. Scores of a model
    that were saved before are left out unless they were asked for this time."""
    if bundle.tensions is None:
        return []
    active = {s: e["content_sha256"] for s, e in bundle.pin.source_obs.items() if e.get("content_sha256")}
    edges = bundle.tensions.query_edges(source_ids, None, active, channel)
    return edges if bundle.nli_enabled else [e for e in edges if not e["kind"].startswith("nli_")]


def _matching(bundle: Any, edges: Sequence[dict[str, Any]], query: str, shares: Any = set.__and__) -> list[dict[str, Any]]:
    """Those of `edges` that share a word with `query`, as `shares` finds them, the rarest words first. Only the paths of the two files and what is
    quoted from them count: not what the relationship is called here, nor who wrote it, nor anything that is withheld."""
    wanted, shared = _words(query, asked=True), []
    for e in edges:
        said = [e[side][k] for side in ("src", "dst") for k in ("source_id", "quote")
                if k == "source_id" or not _is_withheld(bundle.withheld, e[side], e["detail"])]
        if e["kind"] == "ooxml_track_changes" and not _is_withheld(bundle.withheld, e["src"], e["detail"]):
            said.append(e["detail"]["text"])
        shared.append(sorted(shares(wanted, _words(" ".join(said)))))
    common, found = Counter(w for words in shared for w in words), [i for i, words in enumerate(shared) if words]
    weight = lambda i: sum(math.log(1 + len(found) / common[w]) for w in shared[i])
    return [edges[i] for i in sorted(found, key=weight, reverse=True)]


def _part(end: Mapping[str, Any], detail: Mapping[str, Any]) -> str:
    """The page, paragraph or block of rows an end is in, if it is in a document."""
    return end.get("derived", {}).get("locator") or detail.get("locator", "")


def _end(bundle: Any, end: Mapping[str, Any], detail: Mapping[str, Any] = {}) -> dict[str, Any]:
    """One end of a relationship: its file and the pointer that opens it. For a passage that is the unit sharing most of
    it, for a whole page, paragraph or file its first unit. There is no ptr_id when the passage is not in the index."""
    pin, derived = bundle.pin, end.get("derived")
    a, b = (derived["utf8_start"], derived["utf8_end"]) if derived else end["span"] or (0, 0)
    units = [pin.pointers[int(u)] for u in pin._generation.source_to_units.get(end["source_id"], ())]
    if locator := _part(end, detail):
        units = [p for p in units if getattr(p, "locator", "") == locator]
    if b:
        def shared(p: Any) -> int:
            start, stop = (p.utf8_start, p.utf8_end) if derived else (p.byte_start, p.byte_end)
            return min(stop, b) - max(start, a)
        units = [p for p in [max(units, key=shared, default=None)] if p and shared(p) > 0]
    return {"source_id": end["source_id"], **({"ptr_id": make_ptr_id(bundle.cursor, units[0].unit_id)} if units else {})}


def _is_withheld(withheld: Mapping[str, frozenset], end: Mapping[str, Any], detail: Mapping[str, Any]) -> bool:
    """Whether an end is in a paragraph of a Word file that holds a part of a credential, before or after its changes. A part
    cannot be told by itself. So is every paragraph of a file that was not judged yet. `withheld` is that of a bundle, or for
    a file that was just opened what its bytes say."""
    if atlas.chunk.container_kind(end["source_id"]) != "docx":
        return False
    from ._open_guard import EVERY_PART

    known = withheld.get(end["source_id"])
    return known is None or EVERY_PART in known or _part(end, detail) in known


def _quoted(bundle: Any, end: Mapping[str, Any], detail: Mapping[str, Any]) -> str:
    return "[withheld]" if _is_withheld(bundle.withheld, end, detail) else _safe(end["quote"], end["source_id"])


def _redline(withheld: Mapping[str, frozenset], e: Mapping[str, Any]) -> dict[str, Any]:
    """One tracked change exactly as Word recorded it. Neighbours are never joined, whoever made them: `part_idx` counts
    the changes of the document in order, and only the reader can tell whether one replaced the other."""
    d, sid = e["detail"], e["src"]["source_id"]
    text = "" if _is_withheld(withheld, e["src"], d) else _safe(d["text"], sid)
    return {"locator": f"{sid}#{_part(e['src'], d)}", **{k: _safe(d[k], sid) for k in ("author", "date") if d[k]},
            "part_idx": d["part_idx"], {"del": "deleted", "ins": "inserted", "moveFrom": "moved_from_here",
                                        "moveTo": "moved_here"}[d["op"]]: text or "[withheld]"}


def _relations(bundle: Any, source_ids: Sequence[str], query: str) -> dict[str, dict[str, Any]]:
    """The relationships of each source that has some, told from its side: what the files witness, the most telling kinds
    first, then unverified leads, which say so in `channel` and are to be checked with `atlas_open`. Of one kind, those that
    match the query lead."""
    out: dict[str, dict[str, Any]] = {}
    for channel, label, most, rest in (("VERIFIED", "VERIFIED", MAX_RELATIONS, "more_relations"),
                                       ("CANDIDATE", "candidate", MAX_LEADS, "more_candidates")):
        found: dict[str, list[tuple]] = {s: [] for s in source_ids}
        edges = _edges(bundle, channel, source_ids)
        matching = _matching(bundle, edges, query) if query.strip() else []
        have = {e["id"] for e in matching}  # the others are still true of these files
        for e in (*matching, *(e for e in edges if e["id"] not in have)):
            for (here, there), name in zip((("src", "dst"), ("dst", "src")), _RELATIONS.get(e["kind"], ())):
                if name and (sid := e[here]["source_id"]) in found:
                    found[sid].append((_RANK[e["kind"]], name, e, there))
        for sid, rows in found.items():
            rows.sort(key=lambda row: row[0])
            for _, name, e, there in rows[:most]:
                d, item = e["detail"], {"kind": name, "channel": label, **_end(bundle, e[there], e["detail"])}
                if e["kind"] == "ooxml_track_changes":
                    item |= _redline(bundle.withheld, e)
                elif channel == "CANDIDATE":
                    item |= {k: d[k] for k in ("symbol", "reason") if d.get(k)}
                    item |= {"score": round(d["nli_contra"], 2)} if "nli_contra" in d else {}
                elif name == "deprecated_call":
                    item["symbol"] = d["symbol"]
                elif quote := next((_quoted(bundle, e[side], d) for side in ("src", "dst")
                                   if e[side]["quote"] and e[side]["source_id"] == d.get("cited_by")), ""):
                    item["witness"] = quote
                out.setdefault(sid, {}).setdefault("relations", []).append(item)
            if len(rows) > most:
                out[sid][rest] = len(rows) - most
    return out


def _about_it(wanted: set[str], said: set[str]) -> set[str]:
    """The words of a query that a conflict shares. Sharing no more than a year does not count, unless the query says no more."""
    shared = wanted & said
    return shared if any(not _YEAR.fullmatch(w) for w in shared) or all(map(_YEAR.fullmatch, wanted)) else set()


def _disputes(bundle: Any, channel: str, args: Mapping[str, Any]) -> list[dict[str, Any]]:
    """The relationships of one channel that are conflicts, touch a file of the kind asked for and match the query if there is
    one, in the order to show them."""
    edges = [e for e in _edges(bundle, channel) if e["kind"] not in _NOT_A_CONFLICT and (
        args["modality"] == "all" or args["modality"] in (modality_of(e[side]["source_id"]) for side in ("src", "dst")))]
    return _matching(bundle, edges, args["query"], _about_it) if args["query"].strip() else sorted(edges, key=lambda e: _RANK[e["kind"]])


def _dispute(bundle: Any, e: Mapping[str, Any]) -> dict[str, Any]:
    """A whole conflict, with both of its sides."""
    d, item = e["detail"], {"id": e["id"], "kind": _RELATIONS[e["kind"]][0], "channel": e["channel"]}
    if e["channel"] == "CANDIDATE":
        item["label"] = "unverified lead; verify via atlas_open"
    if e["kind"] == "ooxml_track_changes":
        return {**item, **_end(bundle, e["src"], d), **_redline(bundle.withheld, e)}
    for side in ("src", "dst"):
        item[side] = {**_end(bundle, e[side], d), **({"quote": _quoted(bundle, e[side], d)} if e[side]["quote"] else {})}
    item |= {k: d[k] for k in ("symbol", "reason") if d.get(k)}
    return item | ({"score": round(d["nli_contra"], 2)} if "nli_contra" in d else {})


def _pdf_pages(pin: Any, sid: str) -> int:
    shown = {loc for u in pin._generation.source_to_units.get(sid, ())
             if (loc := getattr(pin.pointers[int(u)], "locator", "")).startswith("pdf:page=")}
    unc = (pin.source_obs.get(sid) or {}).get("uncovered_pages")
    return max((len(shown) + (unc or 0), *(int(loc[9:]) + 1 for loc in shown if loc[9:].isdigit())), default=0)


def _spread(pointers: Sequence[Any], k: int) -> dict[str, list[Any]]:
    """The passages of up to `k` files, both in the order they were ranked: the best one of each, and of the leading files the
    second best too, of a PDF only from another page. More from a few files would leave no room for the others."""
    files: dict[str, list[Any]] = {}
    for p in pointers:
        if (mine := files.get(p.source_id)) is None:
            if len(files) < k:
                files[p.source_id] = [p]
        elif len(mine) < 2:
            place = getattr(p, "locator", "")  # a passage of a plain file has none
            pdf = place.startswith("pdf:page=")
            if p.source_id in itertools.islice(files, LEADING_PDF_FILES if pdf else LEADING_FILES) and not (
                    pdf and any(getattr(m, "locator", "") == place for m in mine)):
                mine.append(p)
    return files


def _sources_first(pointers: Sequence[Any], lockfile: Any, terms: Mapping[int, Collection[str]], k: int) -> tuple[list[Any], bool]:
    """The passages with lockfiles moved back, and whether one of those matches. A lockfile holds so many names that it often
    matches by chance, so whatever else matches (has `terms`) comes before it. It stays ahead of what followed it and does not
    match. The first one with a word of the query that no other kind of file among the `k` > 1 shown has gets the last place at
    least: those may have no more than its common words. A lockfile that does not match goes last. The others keep their order."""
    said = lambda p: terms.get(p.unit_id) or ()
    lead = next((n for n, p in enumerate(pointers) if lockfile(p) and said(p)), len(pointers))
    if lead == len(pointers):
        return sorted(pointers, key=lockfile), False

    def place(n: int) -> int:
        lock, match = lockfile(pointers[n]), bool(said(pointers[n]))
        return 3 if lock and not match else 0 if n < lead else 1 if match and not lock else 2

    out = [pointers[n] for n in sorted(range(len(pointers)), key=place)]
    covered = {" ", *(t for ps in _spread(out, k).values() for p in ps if not lockfile(p) for t in said(p))}  # " ": a word not known
    held = next((p for p in out if lockfile(p) and {*said(p)} - covered), None)
    ahead = list(dict.fromkeys(p.source_id for p in itertools.takewhile(lambda p: p is not held, out)))
    if held is not None and len(ahead) >= k > 1:
        out.remove(held)
        out.insert(next(n for n, p in enumerate(out) if p.source_id == ahead[k - 1]), held)
    return out, True


def _window(orient: Any, want: int, certified: Any, clean: int, active: int) -> tuple[Any, list[Any], bool]:
    """What `orient(k)` found, its passages up to the `want`-th that is `certified`, and whether the others kept none of those
    out. Every other passage takes a place in the ranking, so more is asked for until they no longer matter: at first twice
    as many as there should be of them, since only `clean` of the `active` passages are certified and each time costs a
    ranking. It ends after a few times or at `MAX_EXTRA` more, and is not tried if so few are certified that it cannot help."""
    most = min(active, want + MAX_EXTRA)
    hopeless = clean < want and most < active
    asked = want if hopeless else min(most, want + 2 * math.ceil(want * max(active - clean, 0) / max(clean, 1)))
    for left in range(MAX_WIDER, -1, -1):
        found = orient(asked)
        at = [n for n, p in enumerate(found.pointers) if certified(p)]
        if len(at) >= want:
            return found, list(found.pointers[:at[want - 1] + 1]), True
        if len(found.pointers) < asked or asked >= active:  # there is no more to find
            return found, list(found.pointers), True
        if not left or asked >= most or hopeless:
            break
        asked = min(most, asked + want - len(at)) if left > 1 else most
    return found, list(found.pointers), False


def _search(bundle: Any, args: Mapping[str, Any], mask: Any) -> dict[str, Any]:
    from ._diversify import MAX_COMPARED, diversify_candidates, similar_omitted

    k, pin = args["k"], bundle.pin
    skipped = "" if not args["include_bridges"] else "word_search_only" if bundle.bridge_backend is None else (
        "corpus_too_large" if len(pin.active_ids) > MAX_BRIDGE_UNITS else "")
    bridged = args["include_bridges"] and not skipped
    # Asking for more passages leaves the order of the first ones as it is. Bridges leave out every passage asked for, so
    # with them it is only the best one of each file. Near-duplicates can make way only for candidates that are looked at.
    backend, most = bundle.bridge_backend if bridged else bundle.backend, k if bridged else 2 * k
    if varied := not bridged and k > 2 and len(bundle.clean_units) > (most if args["modality"] == "all" else 0):
        most = max(MAX_COMPARED, most)
    code = args["modality"] == "code"
    if (not bridged and varied) or code:
        backend = copy.copy(backend)  # the other searches keep theirs
        backend.folder_diversity = code  # one folder of similar code must not hide the others, however few are asked for
    named = _ASKS_FOR_LOCKFILE.search(args["query"]) is not None
    lockfile = lambda p: not named and _LOCKFILE.fullmatch(p.source_id) is not None
    # Lockfiles alone could be all that is found, so there is room for them beside the passages that are asked for.
    room = 0 if named else min(MAX_EXTRA, 2 * sum(_LOCKFILE.fullmatch(s) is not None for s in pin._src_names))
    withheld = _is_secret_path  # what no reader may open is no hint where to look
    # Few of the passages found are shown, so the terms that tell of one without a preview are looked for only then.
    lazy = not bridged and backend.evidence_set
    # The ranking itself is of the requested kind: of exact copies in files of two kinds it keeps one, which must be of that kind.
    # Nor may a file that is withheld in the end take a place there, of the fewer that are asked for.
    wanted = None
    if args["modality"] != "all":
        import numpy as np

        allowed = {sid for sid in pin._src_names if modality_of(sid) == args["modality"] and not withheld(sid)}
        wanted = allowed.__contains__
        mask = mask & np.fromiter(map(wanted, pin._src_names), bool, len(pin._src_names))[pin._pos_src_idx]
    orient = lambda n: backend.orient(args["query"], k=n, hop2_quota=0, max_per_source=1 if bridged else 2, source_filter=wanted,
                                      **({"include_pointer_terms": False} if lazy else {}))[0]
    most, complete = min(160, 8 * k) if args["modality"] != "all" and not bridged else most, True
    if varied:  # of any kind: that a filter leaves few of them is no reason to look at more
        clean = len(bundle.clean_units)
        found, seen, complete = _window(orient, max(most, min(most + room, clean)), lambda p: p.unit_id in bundle.clean_units and not withheld(
            p.source_id), clean, len(pin.active_ids))
    else:
        seen = (found := orient(most if bridged else most + room)).pointers
    near = found  # the bridges are those of the passages asked for, even if a lockfile among them makes way
    if bridged and room:  # one that alone has a word of the query may be further down
        seen = (found := orient(most + room)).pointers
    kept = lambda p: bool(mask[int(pin.id_to_pos[p.unit_id])]) and not withheld(p.source_id)
    bm25 = (reader := bundle.backend.atlas)._bm25_for(pin)
    ids, groups = [p.unit_id for p in seen], {}  # the first ones found
    matched, about = dict(zip(ids, found.pointer_matched_terms)), dict(zip(ids, found.pointer_terms))
    made_way: list[tuple[str, int]] = []
    # Before any passage is left out: those that a lockfile outranks must not be lost with the places it takes.
    pointers, moved = _sources_first([p for p in seen if kept(p)], lockfile, matched, k)
    # The order of certified passages may then depend on others.
    complete = complete and not (moved and any(p.unit_id not in bundle.clean_units for p in pointers))
    # What matches in a small folder need not make way for the rest of it.
    if varied and (args["modality"] != "all" or sum(p.unit_id in bundle.clean_units for p in pointers) > 2 * k):
        pointers, made_way = diversify_candidates(args["query"], pin, bm25, pointers, mask, bundle.clean_units, k)
    elif args["modality"] == "all":
        pointers = pointers[:k if bridged else 2 * k]
    if len(files := _spread(pointers, k)) < k and args["modality"] != "all":  # the filter left room: add the best word matches
        more = bm25.top_with_scores(args["query"], 2 * k + room, distinct=True, safe_mask=mask)[0]
        files = _spread(_sources_first([*pointers, *(p for u in more if u not in ids and kept(p := pin.pointers[u]))], lockfile,
                                       {**dict.fromkeys(more, (" ",)), **matched}, k)[0], k)  # which word is not known
    # Counted as if there were no passage outside `clean_units`: one may have pushed out a file, or the passage of a file that
    # others made way for. If too many of them kept certified candidates out of sight, nothing is counted. If a file that made
    # way is in the answer all the same, for a passage of another kind, what it made way for gets no count rather than another.
    clean_files = _spread([p for p in pointers if p.unit_id in bundle.clean_units], k)
    counted = similar_omitted(made_way, clean_files, clean_files.keys()) if complete else {}
    left_out = similar_omitted(made_way, clean_files, files.keys() | clean_files.keys())
    alike = {sid: n for sid, n in counted.items() if left_out.get(sid) == n}
    short, witnesses = lambda terms: [t[:MAX_TERM_CHARS] for t in terms], {}
    for n, (sid, passages) in enumerate(files.items()):
        group = groups[sid] = {"source_id": sid, "scope": bundle.scopes.get(sid, ""), "modality": modality_of(sid),
                               "changed": sid in bundle.changed, "spans": []}
        if sid in alike:
            group["similar_omitted"] = alike[sid]
        if n < MAX_LINED_FILES:  # how much there is to read, known since the file was indexed
            lines = bundle.line_count(sid, pin.source_obs[sid]["content_sha256"])
            if lines is None and getattr(passages[0], "locator", "").startswith("pdf:"):
                if pages := _pdf_pages(pin, sid):
                    group["pages"] = pages
            else:
                group["lines"] = lines
        for p in passages:
            words, shown = list(matched.get(p.unit_id, ())), _preview(bundle, p)
            cues = {"matches": words[:6]} if p is passages[0] else {}  # a second passage is kept short
            if p.unit_id not in bundle.previews:  # else the preview says it better, or all of the passage is withheld
                terms = about.get(p.unit_id) or reader._signature_terms(
                    pin, bm25, p.unit_id, 6 if lazy and p.unit_id in matched else 4, witness_cache=witnesses)
                cues["about"] = [t for t in terms if t not in words][:4]
            cue = _safe("; ".join(f"{label}: {', '.join(short(terms))}" for label, terms in cues.items() if terms), sid)
            group["spans"].append(_entry(bundle, p, **shown, **({"cue": cue} if cue else {})))
        if _is_workbook(passages[0]):
            _add_sheets(bundle, group, passages)
    for sid, relations in _relations(bundle, list(groups), args["query"]).items():
        groups[sid].update(relations)
    lost = {"terms_found_nowhere": short(found.zero_hit_terms)[:6]} if found.zero_hit_terms else {}
    # `text_matched` is for `atlas_map` alone. Search by meaning finds something for any query, so passages alone say nothing.
    out: dict[str, Any] = {"hits": list(groups.values()), "text_matched": any(
        matched.get(p.unit_id) for ps in files.values() for p in ps), **lost}
    out["hint"] = ("Previews are cut short. Code/text: Read source_id around :Lstart-Lend, expand only if needed. PDF/DOCX/media: "
                   "atlas_open(ptr_id=...).") if groups else (
        "Nothing matched. Try other words, or call atlas_map without a query for an overview.")
    if bridged:  # one that is near withheld passages alone would tell of them
        out["bridges"] = [_entry(bundle, p, **_preview(bundle, p), near=[_entry(bundle, a)["ptr_id"] for a in anchors])
                          for p, via in zip(near.bridge_pointers, near.bridge_via) if kept(p) and (near is found or p.source_id not in groups)
                          and (anchors := [pin.pointers[u] for u in via if kept(pin.pointers[u])])]
    elif skipped:
        out["bridges_skipped"] = skipped
    return out


def _landscape(bundle: Any, args: Mapping[str, Any], mask: Any) -> dict[str, Any]:
    pin, names = bundle.pin, bundle.pin._src_names
    counts = Counter(pin._pos_src_idx[mask].tolist())  # source index -> spans

    def rank(i: int) -> tuple:  # landmark files first, the shallowest of them leading; then the largest files
        landmark = _LANDMARK.match(names[i].rsplit("/", 1)[-1]) is not None
        return not landmark, landmark and names[i].count("/"), -counts[i], names[i]

    first = lambda i: pin.pointers[int(pin.active_ids[pin._src_pos_idx[pin._src_pos_off[i]]])]
    folders = Counter(names[i].split("/", 1)[0] if "/" in names[i] else "." for i in sorted(counts, key=names.__getitem__))
    return {"files": len(counts), "spans": counts.total(),
            "top_dirs": [{"dir": d, "files": n} for d, n in folders.most_common(12)],
            "landmarks": [_entry(bundle, first(i), scope=bundle.scopes.get(names[i], ""), spans=counts[i])
                          for i in itertools.islice((i for i in sorted(counts, key=rank) if not _is_secret_path(names[i])), args["k"])],
            "active_conflicts": len(_disputes(bundle, "VERIFIED", args)) + len(_recorded(bundle, {**args, "view": "conflicts"})),
            "candidate_conflicts": len(_disputes(bundle, "CANDIDATE", args)),  # unverified leads
            "active_notes": len(_recorded(bundle, {**args, "view": "notes"})),
            "hint": "Search with atlas_map(query=...), or list what disagrees with atlas_map(view=\"conflicts\")."}


# Scripts that put no space between words: Thai, Lao, Burmese, Khmer, kana and Chinese characters.
_UNSPACED = re.compile("[\u0e00-\u0eff\u1000-\u109f\u1780-\u17ff\u3040-\u30ff\u3400-\u9fff\uf900-\ufaff\U00020000-\U0003ffff]+")


def _words(text: str, *, asked: bool = False) -> set[str]:
    """What a query (`asked`) and a record are compared by: words of any language and the parts of identifiers. Where no space
    separates words, every two neighbouring characters stand for one; a query of a single one is looked for as it is."""
    from .tensions import _query_tokens

    if text.isascii():
        return _query_tokens(text)
    # A vowel sign or an accent of its own is a part of the word it is in.
    spelled = "".join(c if c.isalnum() or c == "_" or unicodedata.category(c)[0] == "M" else " "
                      for c in unicodedata.normalize("NFKC", text))
    words: set[str] = set()
    for run in _UNSPACED.findall(spelled):
        for size in (min(2, len(run)),) if asked else (1, 2):
            words.update(run[i:i + size] for i in range(len(run) - size + 1))
    for word in _UNSPACED.sub(" ", spelled).split():
        words |= _query_tokens(word) if word.isascii() else {w for w in word.casefold().split("_") if len(w) > 1}
    return words


# Words that ask for conflicts of any kind, those of them that alone are looked for as they are, and what else such a request is made of.
_CONFLICT_WORDS = frozenset("""
    contradict contradicts contradicted contradicting contradiction contradictions contradictory
    conflict conflicts conflicted conflicting discrepancy discrepancies discrepant inconsistency inconsistencies inconsistent
    mismatch mismatches mismatched mismatching dispute disputes disputed disputing
    disagree disagrees disagreed disagreeing disagreement disagreements
    supersede supersedes superseded superseding supersession supersessions
    amend amends amended amending amendment amendments override overrides overridden overriding overrode outdated stale""".split())
_LONE_NOUNS = frozenset("conflict contradiction discrepancy inconsistency mismatch dispute disagreement supersession amendment override".split())
_REQUEST_WORDS = frozenset("find show list identify locate detect highlight check give tell display please me us".split())
_QUOTED = re.compile("[\"`\u00ab\u00bb\u2018\u201a-\u201f\u2039\u203a\u2e42\u300c-\u300f\u301d-\u301f\ufe41-\ufe44\uff02\uff62\uff63]|(?<!\\w)['\u2019\uff07]|['\u2019\uff07](?!\\w)")  # an apostrophe inside a word quotes nothing


def _conflict_query(query: str) -> str:
    """What a question for conflicts is about: `query` without the words that only ask for them, so empty if it asks for all.
    It is unchanged if it has none, quotes something or would leave nothing to search for. Names such as `conflicts.py` are no such words."""
    from .chunk import _STOPWORDS_V2

    said = [(raw, bare.lower() if bare.isascii() else bare) for raw in query.split() if (bare := raw.strip("()[]{}.,!?;:"))]
    asking = [word for _, word in said if word in _CONFLICT_WORDS]
    if not asking or _QUOTED.search(query) or len(said) == 1 and asking[0] in _LONE_NOUNS:
        return query
    subject = " ".join(raw for raw, word in said if not any(word in known for known in (_CONFLICT_WORDS, _REQUEST_WORDS, _STOPWORDS_V2)))
    return subject if not subject or _words(subject, asked=True) else query


def _recorded(bundle: Any, args: Mapping[str, Any], found: Mapping[str, int] = {}) -> list[dict[str, Any]]:
    """Notes or conflicts that agents recorded: those that share the most words with the query first, then the newest. A
    conflict that shares none is left out when there is a query. A note also counts as near if it cites a file that a search for
    the query `found` (source id -> rank, from 1): its author may have used other words."""
    from .media_obs import media_pointer

    conflicts = args["view"] != "notes"
    records = [r for r in (bundle.traces.conflict_trails if conflicts else bundle.traces.agent_notes)[::-1]
               if args["modality"] == "all" or any(modality_of(u[0]) == args["modality"] for u in r["units"])]
    if args["query"].strip():
        wanted = _words(args["query"], asked=True)
        shares = _about_it if conflicts else set.__and__
        shared = {r["id"]: len(shares(wanted, _words(" ".join((r["summary"], *(u[0] for u in r["units"])))))) for r in records}
        nearness = lambda n, rank, r: (-(n + 2 * (rank <= 20)), rank, -n, -r["tick"], r["id"])
        records = sorted((r for r in records if shared[r["id"]] or not conflicts), key=lambda r: nearness(
            shared[r["id"]], min(found.get(u[0], 21) for u in r["units"]), r))
    told = lambda u: _entry(bundle, bundle.pin.pointers[u[1]]) if len(u) == 4 else {
        "ptr_id": media_pointer(u), "locator": u[0] + (f"#{u[3]}" if u[3] else "")}
    return [{"id": r["id"], "label": r.get("label", r.get("channel")), "summary": _safe(r["summary"]), "recorded_utc": r["wall_utc"],
             "origin_gen_cursor": r.get("origin_gen_cursor"), "pointers": [*map(told, r["units"])]} for r in records]


def _pack(payload: dict[str, Any], lists: Mapping[str, tuple[Sequence[Any], Any]], k: int, rid: Any) -> None:
    """Add to `payload` up to `k` records of each of `lists`, which maps a name to its records and what renders one. A record
    is there whole or not at all, and one that does not fit is passed over for those behind it. The first of every list
    goes in before the rest of any. `omitted` counts what is not shown; `truncated` says that room was the reason."""
    totals = {name: len(records) for name, (records, _) in lists.items()}
    payload |= {"totals": totals, **{name: [] for name in lists}, "omitted": totals, "truncated": True}
    for spare in ("encoder_reason", "coverage_gaps", "watch_state"):
        if (room := -_excess(payload, MAP_BUDGET, rid)) >= HEADER_ROOM or not any(totals.values()):
            break
        payload.pop(spare, None)
    room, passed = -_excess(payload, MAP_BUDGET, rid), False
    left = {name: map(render, records[:MAX_TRIED]) for name, (records, render) in lists.items()}
    for most in (1, k):
        for name, records in left.items():
            while len(payload[name]) < min(most, totals[name]):
                if room < LEAST_RECORD or (record := next(records, None)) is None:
                    passed = True
                    break
                if (size := _wire_bytes(record) + 1) <= room:  # and the comma before it
                    payload[name].append(record)
                    room -= size
                else:
                    passed = True
    payload["omitted"] = {name: n for name in lists if (n := totals[name] - len(payload[name]))}
    for name, needed in (("omitted", payload["omitted"]), ("truncated", passed)):
        if not needed:
            del payload[name]


def _unlist_sheets(payload: Mapping[str, Any]) -> Iterator[None]:
    """Remove one thing at a time that is told of workbooks beside their passages: first the sheets of the outlines, then what the
    locators or previews of the passages say too. `atlas_open` tells all of it, so no passage makes way for any."""
    for hit in payload.get("hits", [])[::-1]:
        while outline := hit.get("sheet_outline"):
            outline.pop()
            hit["sheets_omitted"] = hit.get("sheets_omitted", 0) + 1
            if not outline:
                del hit["sheet_outline"]
            yield
    for hit in payload.get("hits", [])[::-1]:
        if hit.pop("populated_sheets", None):
            for name in ("sheet_count", "sheets_omitted"):
                hit.pop(name, None)
            for span in hit["spans"]:
                for name in ("sheet_index", "sheet_name", "row_range"):
                    span.pop(name, None)
            yield


def _uncount(payload: Mapping[str, Any]) -> Iterator[None]:
    """Remove one thing beside the passages of workbooks, then one count of near-duplicates at a time: nothing else in a reply is worth less."""
    yield from _unlist_sheets(payload)
    yield from (None for hit in payload.get("hits", [])[::-1] if hit.pop("similar_omitted", None))


def _shed(payload: dict[str, Any]) -> Iterator[None]:
    """Remove one thing from the reply to a search, an overview or a list of notes at a time, the least useful first."""
    hits, bridges = payload.get("hits", []), payload.get("bridges", [])
    spans = [span for hit in hits for span in hit["spans"]]

    def drop(name: str, keep: int) -> Iterator[None]:
        while len(items := payload.get(name, ())) > keep:
            part = {"hits": "spans", "notes": "pointers"}.get(name)  # the only entries that may lose a part
            if part and len(items[-1][part]) > 1:
                items[-1][part].pop()
                if name == "notes":
                    items[-1]["pointers_omitted"] = items[-1].get("pointers_omitted", 0) + 1
            else:
                items.pop()
            if name == "bridges":
                payload["bridges_omitted"] = payload.get("bridges_omitted", 0) + 1
            yield

    def strip(items: Sequence[dict[str, Any]], *names: str) -> Iterator[None]:
        for name in names:
            for item in items[::-1]:
                if item.pop(name, None):
                    yield

    yield from _uncount(payload)
    for hit in hits[::-1]:  # leads before anything that is verified
        while (relations := hit.get("relations")) and relations[-1]["channel"] == "candidate":
            relations.pop()
            hit["more_candidates"] = hit.get("more_candidates", 0) + 1
            if not relations:
                del hit["relations"]
            yield
    for hit in hits[::-1]:
        if len(relations := hit.get("relations", ())) > 1:
            hit["more_relations"] = hit.get("more_relations", 0) + len(relations) - 1
            del relations[1:]
            yield
    yield from strip(bridges, "preview")
    yield from strip(spans[3:], "preview")  # a pointer without a preview is still worth more than no pointer
    for name, keep in (("top_dirs", 0), ("landmarks", 0), ("bridges", 2 * KEPT_BRIDGES), ("hits", 4),
                       ("bridges", KEPT_BRIDGES), ("hits", 1), ("bridges", 0)):
        yield from drop(name, keep)
    yield from strip(hits, "relations", "scope")
    yield from strip(spans[:1], "preview", "cue")
    if payload.pop("terms_found_nowhere", None):  # and what is said of it
        if "hint" in payload:
            payload["hint"] = payload["hint"].replace(LOST_TERMS, "")
        yield
    for name in ("hits", "notes"):
        yield from drop(name, 0)
    yield from strip([payload], "encoder_reason", "coverage_gaps", "watch_state")


def _media_ptr(source: Any, locator: str) -> str:
    return source.pointer + (f"#{locator}" if ":" in locator else "")


def _spoken_at(record: Mapping[str, Any]) -> str:
    """When what a transcript tells was said, such as `[00:25.000\u201300:49.120]`."""
    clock = lambda ms: f"{ms // 60000:02d}:{ms // 1000 % 60:02d}.{ms % 1000:03d}"
    start, end = video_span(record["locator"]) or (record["metadata"]["start_ms"], record["metadata"]["end_ms"])
    return f"[{clock(start)}\u2013{clock(end)}]"


def _transcription(daemon: Any, store: Any, source: Any) -> dict[str, Any]:
    """How much of a recording was transcribed. `stt_status` is `complete` (to its end, but what the acoustic gate skipped was
    not transcribed, and is no proof of silence), `partial` when that left out some of what passed the gate, `pending`,
    or why there is no more to come: `disabled`, `model_missing`, `model_invalid`, or `failed` for a `reason` of this file."""
    from . import _moonshine

    state = store.transcript_state(source)
    blocked = daemon.transcription_blocked(source, state)
    if state is None:
        looked = store.page_progress.get(source.source_id)
        if blocked is None and (store.stt_overflow(source) or looked and tuple(looked[:2]) == source[1:3]
                                and store.stt_progress_capped):
            blocked = "too_many_recordings"
        return {"stt_status": "failed", "blocked": True, "reason": blocked} if blocked else {"stt_status": "pending"}
    ms = lambda sample: sample * 1000 // state["rate"]
    if (whole := state["next_sample"] >= state["samples"]):
        status = "partial" if state["gaps"] else "complete"
    else:
        status = ("failed" if blocked else "pending") if (status := _moonshine.find_model()[0]) == "ready" else status
    return {"stt_status": status, **({"blocked": True, "reason": blocked} if status == "failed" else {}),
            "done_ms": ms(state["samples"] if whole else state["next_sample"]), "total_ms": ms(state["samples"]),
            **({"gaps": state["gaps"][:MAX_GAPS], "gap_count": len(state["gaps"]) + state.get("gaps_omitted", 0)}
               if state["gaps"] else {})}


def _media_text(record: Mapping[str, Any]) -> str:
    """What was recognized, on one line."""
    text = record["text_excerpt"] or "; ".join(
        " ".join(str(o[k]) for k in ("title", "subject", "content", "uri", "file", "name") if o.get(k)) or f"{o.get('kind')} to page {o.get('page')}"
        for o in record["semantic_objects"])
    if sounds := record["acoustic_occurrences"]:
        text = "sound at " + ", ".join(f"{o['start_s']:.1f}-{o['end_s']:.1f} s" for o in sounds[:4])
    text = _safe(" ".join(text.split()), record["source_id"])
    if record["modality"] in ("audio_transcript", "video_transcript"):
        text = f"{_spoken_at(record)} {text}"
    return text if len(text) <= MEDIA_CHARS else text[:MEDIA_CHARS - 1] + "\u2026"


def _named_video(census: Any, args: Mapping[str, Any]) -> str | None:
    """The one current video that a search of videos asks for by nothing but its exact name: its source id, else its file name if no
    other video has that. None for any other search, which is about all of them."""
    name = args["query"].strip()
    if args["modality"] != "video" or not name:
        return None
    videos = [sid for sid, source in census.sources.items() if source.modality == "video" and sid.endswith(name)
              and not _is_secret_path(sid) and not atlas.snapshot.is_withheld_path(sid)]
    alike = [sid for sid in videos if sid.rpartition("/")[2] == name]
    return name if name in videos else alike[0] if len(alike) == 1 else None


_UNAMBIGUOUS_VIDEO_CONCEPTS = frozenset(("jitter", "camera", "flicker", "diverge", "sync", "pitch", "timbre"))


def _video_barred(daemon: Any, census: Any, store: Any, source: Any, a: int, b: int) -> bool:
    return store.pixel_inspection(census, source.source_id, f"video:t={a}..{b}") == "secret" or daemon.is_secret(source, (a, b))


def _measured_parts(store: Any, source: Any, rows: Any, spec: str, barred: Callable[[int, int], bool]) -> Iterator[Any]:
    """The parts of a video that can be shown and in which anything was measured, in the order of their time. After them, for when all of
    those are `barred`, shorter ones made of whole seconds in each of which something was measured and none is `barred`: of 10 and of 5
    seconds, then of 5 and of 1 wherever they fit. Those are looked for in the first `MAX_BARRED_ROWS` seconds that were measured, wherever
    in the video they are."""
    from . import temporal

    begins, ends, spans = rows["start_ms"].astype("i8"), rows["start_ms"].astype("i8") + rows["duration_ms"], store.video_spans(source)

    def part(a: int, b: int, i: int, j: int) -> Iterator[Any]:
        if temporal.is_observed(rows[i:j]) and store.span_shards(source, (a, b), spec):
            coverage = round(float((rows["flags"][i:j] & temporal.FLAG_GAP == 0).mean()), 3)
            yield temporal.Window(a, b, 0.0, *temporal.describe(rows, i, j), 0.0, coverage)

    for a, b in temporal.subwindows(0, spans[-1][1], spans) if spans else ():
        yield from part(a, b, int((ends <= a).sum()), int((begins < b).sum()))
    known = temporal.observed(rows).nonzero()[0][:MAX_BARRED_ROWS].tolist()
    clean = {i for i in known if not barred(int(begins[i]), int(ends[i]))}
    for size, step in ((10, 5), (5, 5), (5, 1), (1, 1)) if len(clean) < len(known) else ():
        for i in known:
            if i % step == 0 and clean.issuperset(range(i, i + size)):
                yield from part(int(begins[i]), int(ends[i + size - 1]), i, i + size)


def _moments(daemon: Any, bundle: Any, args: Mapping[str, Any], deadline: float) -> tuple[list[dict[str, Any]], bool, str]:
    """`(parts of videos, whether they go before words that match, a note)`. They are those in which what the query asks for was measured
    most, such as movement, color, cuts or pauses; if it asks for nothing of the kind, some with any activity from all over a video,
    but only if videos were asked for. The best are looked at more closely if the question is about movement and this computer has
    nothing else to do; what is not done by `deadline` is told as it is. If a video is asked for by its name, they are of that one alone,
    what its name says is not taken for a question, and the first is one that may be shown, if there is any."""
    from . import temporal
    from .chunk import tokenize_generic
    from .media_worker import MAX_REFINED, MAX_REFINED_MS, stt_spec

    census, store, kind, text = bundle.media_census, bundle.media_obs, args["modality"], args["query"].strip()
    if census is None or store is None or kind not in ("all", "video") or not text:
        return [], False, ""
    scope = _named_video(census, args)
    query = temporal.parse_temporal_query("" if scope else text)
    named = [c for c in query.concepts if c not in ("sequence", "region")]
    if kind == "all" and not named:
        return [], False, ""
    non_temporal = ({t for t in tokenize_generic(text) if len(t) >= 4 and not any(p.search(t) for _, p, _ in temporal._CONCEPTS)}
                    if scope is None and named else set())
    stems = ({sid: non_temporal & {t for st in (Path(sid).stem,) for t in (*tokenize_generic(st), *tokenize_generic(st.replace("_", " "))) if len(t) >= 4}
              for sid, s in census.sources.items() if s.modality == "video" and not _is_secret_path(sid) and not atlas.snapshot.is_withheld_path(sid)}
             if non_temporal else {})
    video_scoped = bool(scope) or any(stems.values())
    most = MAX_MOMENTS if kind == "all" else args["k"] if query.concepts else min(args["k"], MAX_MEDIA_FOUND)
    said: dict[str, list[tuple[int, int, float]]] = {}
    for r in store.search(text, census, k=50, admits=lambda s: s.modality == "video" and scope in (None, s.source_id)
                          and not _is_secret_path(s.source_id), stt_spec=stt_spec()):
        if at := video_span(r["locator"]) or (ms := video_moment(r["locator"])) is not None and (ms, ms + 1000):
            said.setdefault(r["source_id"], []).append((*at, r["score"]))
    top = max((weight for some in said.values() for *_, weight in some), default=1.0) or 1.0
    barred = functools.partial(_video_barred, daemon, census, store)
    withheld = lambda source, w: barred(source, w.start_ms, w.end_ms)
    use_dense = (kind == "video" or video_scoped) and bool(query.concepts) and any(name in temporal.MOVING for name in query.weights)
    rank_k = max(most, MAX_REFINED) if use_dense and "jitter" in query.concepts and not query.ordered else most
    found, room, skipped, spec = [], MAX_SEARCHED_ROWS, 0, temporal.temporal_spec()
    for sid in sorted((s for s in store.video_temporal_progress if s in census.sources and scope in (None, s)), key=lambda s: (s not in said, s)):
        source, size = census.sources[sid], sum(shard["rows"] for shard in store.video_temporal_progress[sid][2]["shards"])
        if _is_secret_path(sid) or not size:
            continue
        if size > room:
            skipped += 1
            continue
        if (rows := daemon.video_rows(store, source)) is None:
            continue
        room -= size
        boost = 0.15 * len(stems[sid]) / len(non_temporal) if stems.get(sid) else 0.0
        for w in temporal.rank_windows(rows, query, rank_k, near=[(a, b, weight / top) for a, b, weight in said.get(sid, ())]):
            w = w._replace(score=round(w.score + boost, 4)) if boost else w
            if (kind != "all" or w.score >= MIN_MOMENT) and store.span_shards(source, (w.start_ms, w.end_ms), spec):
                found.append((source, w))
        if scope and all(withheld(*one) for one in found):  # nor if nothing in it moves or sounds
            parts = lambda: ((source, w) for w in _measured_parts(store, source, rows, spec, functools.partial(barred, source)))
            lead = next((one for one in parts() if not withheld(*one)), None) or (None if found else next(parts(), None))
            found = [lead, *found] if lead else found
    if query.concepts and found:
        best_score = max(w.score for _, w in found)
        found = [(source, w) for source, w in found if w.score >= min(best_score, NEAR_BEST * best_score)]
    if query.ordered or not query.concepts:  # those of one video stay in the order of their time
        best: dict[str, float] = {}
        for source, w in found:
            best[source.source_id] = max(w.score, best.get(source.source_id, w.score))
        found.sort(key=lambda one: (-best[one[0].source_id], one[0].source_id, one[1].start_ms))
    else:
        found.sort(key=lambda one: (-one[1].score, one[0].source_id, one[1].start_ms))
    if scope:
        found.sort(key=lambda one: withheld(*one))
    pool, closer, state, tried, slice_of = found[:rank_k], {}, "coarse", [], {}
    if use_dense:
        left = MAX_REFINED_MS
        for source, w in pool[:MAX_REFINED]:
            sa = w.start_ms + max(0, w.end_ms - w.start_ms - 5000) // 2000 * 1000
            sa, sb = ((sa, sb) if store.span_shards(source, (sa, sb := min(w.end_ms, sa + 5000)), spec) else (w.start_ms, w.end_ms))
            if sb - sa <= left:
                slice_of[source, w.start_ms, w.end_ms] = sub = (source, sa, sb)
                if sub not in tried:
                    tried, left = [*tried, sub], left - (sb - sa)
        closer, state = daemon.look_closer(bundle, tried, deadline, query.region)
    told = []
    for source, w in pool:
        sub, locator = slice_of.get((source, w.start_ms, w.end_ms)), f"video:t={w.start_ms}..{w.end_ms}"
        seen = closer.get(sub) if sub else None
        more = temporal.dense_signal(seen, query.where) if seen else None
        signals = [*([more] if more else ()), *w.signals][:temporal.MAX_SIGNALS]
        hidden = withheld(source, w)
        told.append((bool("jitter" in query.concepts and more and more.startswith("rapid")), w.score, {
            "source_id": source.source_id, "ptr_id": _media_ptr(source, locator), "modality": "video", "start_ms": w.start_ms, "end_ms": w.end_ms,
            "signals": signals, "baseline_ms": [*(w.baseline_ms or ())], "refinement": "complete" if seen else state if sub is not None else "coarse",
            "coverage": w.row_coverage, "query_coverage": w.coverage, "trust_tier": "derived_untrusted", **({"pixels": "withheld"} if hidden else {"open_hint": "render=true"})}))
    if not query.ordered:  # what was asked for and was seen to be there goes first
        told.sort(key=lambda one: not one[0])
    told = told[:most]
    lead_out = (kind == "video" and bool(query.concepts)) or (kind == "all" and max((sc for _, sc, _ in told), default=0.0) >= 0.45
               and (video_scoped or bool(set(query.concepts) & _UNAMBIGUOUS_VIDEO_CONCEPTS)))
    notes = ["Measured movement, color and sound only: they do not show what anybody felt or meant."] if {"shift", "jitter"} & {*query.concepts} and told else []
    if skipped:
        notes.append(f"Not all measurements were searched: {skipped} video{'s' * (skipped > 1)} did not fit into one search.")
    return [item for *_, item in told], lead_out, " ".join(notes)


def _media(daemon: Any, bundle: Any, args: Mapping[str, Any], matched_text_hits: bool = False,
           moments: tuple[Sequence[dict[str, Any]], bool, str] = ((), False, "")) -> dict[str, Any] | None:
    """What was recognized in images, sound, video and PDF pages that matches the query, then such files whose name does: with
    two of its words when a search of everything found text with any of them. The files themselves without a query. None when
    there is nothing to tell. Parts of videos from `_moments` take turns with what was recognized, or come after it. A video that is
    asked for by its name is told alone, and first of all by a part of it that was measured, or as a whole if there is none."""
    from .chunk import tokenize_generic
    from .media_worker import extractor_spec, stt_spec

    census, store, kind, read_by = bundle.media_census, bundle.media_obs, args["modality"], functools.cache(extractor_spec)
    if census is None or store is None or kind in ("text", "code", "config"):
        return None
    most, query = MAX_MEDIA_FOUND if kind == "all" else args["k"], args["query"].strip()
    asked = lambda s: kind in ("all", s.modality) and not _is_secret_path(s.source_id)
    sources = [s for _, s in sorted(census.sources.items()) if asked(s)]
    files = Counter(s.modality for s in sources if s.modality != "pdf")
    scope = _named_video(census, args)
    sources = [s for s in sources if scope in (None, s.source_id)]
    found: dict[tuple[str, str], dict[str, Any]] = {}

    def tell(source: Any, locator: str, text: str = "", what: str = "", **more: Any) -> None:
        if len(found) < most and (key := (source.source_id, locator)) not in found:
            pixels = None if source.modality == "audio" else store.pixel_inspection(census, source.source_id, locator)
            if pixels == "secret":  # nor what is said there leads to its pictures
                more.pop("open_hint", None)
            found[key] = {"ptr_id": _media_ptr(source, locator), "source_id": source.source_id, "locator": locator, "modality": source.modality,
                          **({"kind": what, "text": text} if text else {}), **({"pixels": {"clean": "inspected", "secret": "withheld"}.get(
                              pixels, "uninspected")} if source.modality != "audio" else {}), **more}

    place = lambda s: "pdf:page=0" if s.modality == "pdf" else "audio" if s.modality == "audio" else "image" if s.modality == "image" else "video"
    if query:
        parts, lead, _ = moments
        waiting = iter(parts)

        def show(some: Iterable[dict[str, Any]]) -> None:
            for item in some:
                if len(found) < most:
                    found.setdefault((item["source_id"], item["ptr_id"].partition("#")[2]), item)

        if scope:
            show(itertools.islice(waiting, 1))
        measured = bool(found)
        for r in store.search(query, census, k=50, admits=lambda s: asked(s) and scope in (None, s.source_id), stt_spec=stt_spec()):
            if lead:
                show(itertools.islice(waiting, 1))
            at, more = r["locator"], {}
            if r["modality"] == "video_transcript":  # a part that can be shown, not always all in which it was said
                at = r["ptr_id"].partition("#")[2] or "video"
                more = {**({"subwindow_ptr_ids": r["subwindow_ptr_ids"]} if "subwindow_ptr_ids" in r else {}),
                        **({"open_hint": "render=true"} if video_span(at) else {})}
            elif r["modality"] == "video_keyframe" and daemon.shown_keyframe(bundle, census.sources[r["source_id"]], at, read_by()):
                more = {"open_hint": "render=true"}
            tell(census.sources[r["source_id"]], at, _media_text(r), r["modality"], **more)
        show(waiting)
        if scope and not measured:  # however much was recognized in it
            recognized = dict(found)
            found.clear()
            if whole := recognized.pop((scope, "video"), None):
                found[scope, "video"] = whole
            else:
                tell(census.sources[scope], "video")
            found.update(itertools.islice(recognized.items(), most - 1))
        terms, need = list(dict.fromkeys(tokenize_generic(query))), 2 if kind == "all" and matched_text_hits else 1
        named = [s for s in sources if s.modality != "pdf" and sum(t in s.source_id.lower() for t in terms) >= need]
    else:
        named = [s for s in sources if s.modality != "pdf"]
    told = {sid for sid, _ in found}
    for source in named:
        if source.source_id not in told:
            tell(source, place(source))
    if not found and (query or not files) and kind == "all" and not moments[2]:
        return None
    return {"media_rev": census.media_rev, "files": dict(files), "trust_tier": "derived_untrusted",
            **({"note": moments[2]} if moments[2] else {}), "found": list(found.values())}


def _make_room(payload: dict[str, Any], rid: Any) -> None:
    """Shorten a reply to a search or an overview until it fits: counts of near-duplicates first, then the last previews."""
    previews = (None for hit in payload.get("hits", [])[::-1] for span in hit["spans"][::-1] if span.pop("preview", None))
    for _ in itertools.chain([None], _uncount(payload), previews, _shed(payload)):
        if _excess(payload, MAP_BUDGET, rid) <= 0:
            return


def _add_media(payload: dict[str, Any], daemon: Any, bundle: Any, args: Mapping[str, Any], rid: Any, matched_text_hits: bool,
               moments: Callable[[], tuple[Sequence[dict[str, Any]], bool, str]] = lambda: ((), False, "")) -> bool:
    """Tell of media with the room that is left. The rest of the reply is final by then: nothing but the counts of
    near-duplicates makes way for media, only, if need be, for `media_omitted`, which counts what was found and does not fit."""
    try:
        try:
            parts = moments()
        except Exception as exc:  # noqa: BLE001 - what was recognized is told either way
            print(f"atlas: parts of videos could not be ranked: {type(exc).__name__}: {exc}", file=sys.stderr)
            parts = (), False, ""
        told = _media(daemon, bundle, args, matched_text_hits=matched_text_hits, moments=parts)
    except Exception as exc:  # noqa: BLE001 - what is found in text is answered either way
        print(f"atlas: media could not be told: {type(exc).__name__}", file=sys.stderr)
        return True
    if told is None:
        return False
    found = told["found"]
    counts = _uncount(payload)
    while _excess({**payload, "media": told}, MAP_BUDGET, rid) > 0 and next(counts, True) is None:
        payload["truncated"] = True
    for omitted in ({}, {"media_omitted": len(found), "truncated": True}):  # only if not all of them fit, room to say so
        told["found"], room = [], -_excess({**payload, "media": told | {"found": []}, **omitted}, MAP_BUDGET, rid)
        for item in found:
            if (size := _wire_bytes(item) + (1 if told["found"] else 0)) <= room:
                told["found"].append(item)
                room -= size
        if room >= 0 and len(told["found"]) == len(found):
            payload["media"] = told
            break
    else:
        if not found:
            return False
        payload |= {"media_omitted": len(found) - len(told["found"]), "truncated": True}
        if told["found"]:
            payload["media"] = told
        else:
            kinds = " or ".join(f'modality="{kind}"' for kind in dict.fromkeys(item["modality"] for item in found))
            payload["hint"] += " Media matched too but did not fit: ask again with " + (
                f"{kinds}." if args["modality"] == "all" else "a smaller k.")
            _make_room(payload, rid)
            return False
    if told["found"] and not (payload.get("hits") or payload.get("landmarks")):
        kinds = {item["modality"] for item in told["found"]}
        hint = payload["hint"]
        if kinds <= {"image", "pdf"}:
            recovery = "look at it with atlas_open(ptr_id=..., render=true)."
        elif kinds == {"video"}:
            recovery = ("open it with atlas_open(ptr_id=...) for what was read, said and measured there. render=true shows the pictures of a "
                        "pointer that names a part, video:t=<start>..<end>.")
        elif kinds == {"audio"}:
            recovery = "open it with atlas_open(ptr_id=...) for available transcript and sound activity."
        else:
            recovery = "open these with atlas_open(ptr_id=...); use render=true only for images, PDF pages and video:t=<start>..<end>."
        payload["hint"] = "No text matched, but `media` did. It is recognized, not verified: " + recovery
        if _excess(payload, MAP_BUDGET, rid) > 0:
            payload["hint"] = hint
    return False


def _code_pointer(bundle: Any, sid: str, start: int, end: int) -> Any | None:
    """The active certified indexed passage sharing most exact bytes with a syntactic witness."""
    pin = bundle.pin
    eligible = [pin.pointers[int(u)] for u in pin._generation.source_to_units.get(sid, ()) if int(u) in bundle.clean_units
                and int(u) in pin.active_set and bool(pin._pos_safe_mask[int(pin.id_to_pos[int(u)])])]
    overlap = lambda p: max(0, min(end, p.byte_end) - max(start, p.byte_start))
    return max((p for p in eligible if overlap(p) > 0), key=lambda p: (overlap(p), -int(p.unit_id)), default=None)


def _fits_without_sheets(payload: dict[str, Any], rid: Any) -> bool:
    """Whether a reply fits, once as much of the outlines of workbooks as need be is left out."""
    return any(_excess(payload, MAP_BUDGET, rid) <= 0 for _ in itertools.chain([None], _unlist_sheets(payload)))


def _hint_at_sheets(payload: dict[str, Any], rid: Any) -> None:
    """Say how to read a workbook, if one was found and there is room for it."""
    plain = payload.get("hint", "")
    if any(atlas.chunk.container_kind(hit["source_id"]) == "xlsx" for hit in payload.get("hits", ())):
        payload["hint"] = plain + " XLSX: atlas_open gives whole rows; go on with its sheet_nav."
        if _excess(payload, MAP_BUDGET, rid) > 0:
            payload["hint"] = plain


def _recheck_hints(daemon: Any, bundle: Any, payload: dict[str, Any]) -> None:
    """Lead to no picture of a video in which a secret was seen since the answer was made, even if that is known in memory alone. The caller
    holds the fence, and `bundle` has the media that the answer was made from. What it leaves out is never shorter than what it adds."""
    for item in payload.get("media", {}).get("found", ()):
        if item["modality"] == "video" and item.get("open_hint") == "render=true":
            locator = item["ptr_id"].partition("#")[2]
            span = video_span(locator) or (ms := video_moment(locator)) is not None and (ms, ms + 1)
            if not span or daemon.is_secret(bundle.media_census.sources[item["source_id"]], span):
                del item["open_hint"]
                item["pixels"] = "withheld"


def _enrich_code(payload: dict[str, Any], bundle: Any, args: Mapping[str, Any], rid: Any,
                 memo: tuple[dict[str, Any], dict[str, int]] | None = None) -> dict[str, Any]:
    """Bounded request-local code structure, added only in space left by every incumbent answer component."""
    hits, cache = payload.get("hits", ()), getattr(bundle, "code_bytes", {})
    if args["view"] != "search" or not args["query"].strip() or args["include_bridges"] or args["modality"] not in ("code", "all") \
            or not hits or args["modality"] == "all" and hits[0]["source_id"] not in cache:
        return payload
    pin, chosen, total = bundle.pin, [], 0
    facts, sizes = memo or ({}, {})
    for hit in hits:
        sid = hit["source_id"]
        entry = cache.get(sid)
        units = [int(u) for u in pin._generation.source_to_units.get(sid, ())]
        if entry is None or entry[0] != pin.source_obs[sid]["content_sha256"] or not units or any(
                u not in bundle.clean_units or u not in pin.active_set for u in units):
            continue
        fresh = sid not in sizes
        if fresh and (len(sizes) >= 4 or sum(sizes.values()) + len(entry[1]) > 256 * 1024):
            continue
        if total + len(entry[1]) <= 256 * 1024:
            chosen.append((hit, entry[1]))
            total += len(entry[1])
            if fresh: sizes[sid] = len(entry[1])
        if len(chosen) == 4:
            break
    if not chosen:
        return payload
    from . import struct_code
    for hit, data in chosen:
        sid = hit["source_id"]
        if sid not in facts:
            facts[sid] = struct_code.analyze(sid, data, deadline=time.perf_counter() + _scope_open.MAX_SCOPE_WORK_S)
    facts = {sid: fact for sid, fact in facts.items() if fact is not None and (entry := cache.get(sid)) is not None
             and entry[0] == pin.source_obs[sid]["content_sha256"]}
    if not facts:
        return payload
    before = copy.deepcopy(payload)
    for hit, data in chosen:
        if (fact := facts.get(hit["source_id"])) is None:
            continue
        p = _resolve(bundle, hit["spans"][0]["ptr_id"])
        if (scope := struct_code.enclosing(data, p.byte_start, p.byte_end, fact)) is not None:
            first, last = _scope_open.line_range(data, scope.start, scope.end)
            hit["spans"][0]["cue"] = "; ".join(x for x in (hit["spans"][0].get("cue"), f"scope: L{first}-L{last}") if x)
    seed_hit, seed_data = chosen[0]
    if seed_hit["source_id"] not in facts:
        return payload if _fits_without_sheets(payload, rid) else before
    p = _resolve(bundle, seed_hit["spans"][0]["ptr_id"])
    seed = struct_code.Anchor(p.source_id, p.byte_start, p.byte_end)
    for lead in () if seed_hit.get("relations") else struct_code.neighbors(args["query"], seed, facts):
        target = _code_pointer(bundle, lead.target_id, lead.target_start, lead.target_end)
        entry = cache.get(lead.target_id)
        if target is None or entry is None:
            continue
        data = entry[1]
        first, last = _scope_open.line_range(data, lead.target_start, lead.target_end)
        seed_hit.setdefault("relations", []).append({"kind": lead.kind, "channel": "candidate", "source_id": lead.target_id,
            "ptr_id": make_ptr_id(bundle.cursor, target.unit_id), "symbol": lead.name, "witness": f"L{first}-L{last}"})
    return payload if _fits_without_sheets(payload, rid) else before

def _pdf_text_match(bundle: Any, query: str) -> bool:
    """Whether a positive lexical match lives in an extracted PDF text file, without naming that file."""
    import numpy as np

    pin = bundle.pin
    admitted = np.array([s.lower().endswith(".pdf.txt") and not _is_secret_path(s) and not atlas.snapshot.is_withheld_path(s)
                         for s in pin._src_names] or [False])
    mask = pin._pos_safe_mask & admitted[pin._pos_src_idx]
    return bool(bundle.backend.atlas._bm25_for(pin).top_with_scores(query, 1, safe_mask=mask)[0])

def atlas_map(daemon: Any, bundle: Any, args: dict[str, Any], session: str, rid: Any = LONGEST_ID) -> dict[str, Any]:
    import numpy as np

    args["k"] = max(1, min(20, args["k"]))
    if len(args["query"]) > MAX_QUERY_CHARS:
        raise ToolError("invalid_arguments", argument="query", expected=f"at most {MAX_QUERY_CHARS} characters")
    stats, bundle = daemon.stats, daemon.vouched(bundle)
    pin, view = bundle.pin, args["view"]
    if view == "conflicts":
        args = {**args, "query": _conflict_query(args["query"])}
    header = {"gen_cursor": bundle.cursor, "watch_state": daemon.watch_state(), "encoder_mode": bundle.encoder_mode,
              "encoder_reason": bundle.encoder_reason[:MAX_REASON_CHARS], "modality_counts": bundle.modalities,
              "coverage_gaps": bundle.coverage}
    if asked := bool(args["query"].strip()):  # the overview tells the rest; a search says only what is out of the ordinary
        unremarkable = {"encoder_reason": True, "modality_counts": True, "coverage_gaps": not any(bundle.coverage.values()),
                        "watch_state": header["watch_state"]["state"] == "watching"}
        header = {name: value for name, value in header.items() if not unremarkable.get(name)}
    if view == "conflicts":  # what the files themselves witness first, then what agents reported, then guesses
        payload = {**header, "hint": "Open both sides with atlas_open(ptr_id=...) before you report a conflict."}
        if bundle.tensions is not None and bundle.tensions.needs_reconcile:
            payload["scan_pending"] = True  # not every file has been searched for relationships yet
        notes = ((" Not every file has been searched for relationships yet." if payload.get("scan_pending") else "")
                 + ("" if bundle.nli_enabled else " NLI scoring is disabled."))
        payload["hint"] += notes
        show = functools.partial(_dispute, bundle)
        _pack(payload, {"verified": (_disputes(bundle, "VERIFIED", args), show), "conflicts": (_recorded(bundle, args), dict),
                        "candidates": (_disputes(bundle, "CANDIDATE", args), show)}, args["k"], rid)
        if not any(payload["totals"].values()):
            payload["hint"] = ("No known conflict matches these filters. Other conflicts may exist." if asked or args["modality"] != "all" else
                               "No verified conflicts, recorded conflict traces or candidate leads are currently available. This does not establish agreement.") + notes
        _make_room(payload, rid)
        _require_current(daemon, bundle, records=True)
        return payload
    mask = pin._pos_safe_mask
    if args["modality"] != "all":
        mask = mask & np.array([modality_of(s) == args["modality"] for s in pin._src_names] or [False])[pin._pos_src_idx]
    if view == "search":
        body = (_search if asked else _landscape)(bundle, args, mask)
        if asked:
            _fill_deferred_previews(daemon, bundle, body, rid)
        unread = bundle.coverage.get("media_not_indexed", {}).get(args["modality"], 0) - bundle.modalities.get(args["modality"], 0)
        if unread > 0 and not (body.get("hits") or body.get("landmarks")):
            body["hint"] = (f"media_not_indexed: this folder has {unread} {args['modality']} file(s) that Atlas has not read, so "
                            "an empty answer does not mean there are none. List and inspect them directly.")
    else:
        near = _search(bundle, {**args, "view": "search", "k": 20, "include_bridges": False}, mask)["hits"] if asked else ()
        seen = {r["source_id"]: r for r in bundle.media_obs.search(args["query"], bundle.media_census, 50, lambda s: args["modality"] in (
            "all", s.modality))}.values() if asked and bundle.media_obs else ()  # a word matched: before the text that ranks alike
        ranked = dict.fromkeys(hit["source_id"] for pair in itertools.zip_longest(seen, near) for hit in pair if hit)
        notes = _recorded(bundle, args, {sid: rank for rank, sid in enumerate(itertools.islice(ranked, 20), 1)})
        body = {"totals": {"notes": len(notes)}, "notes": notes[:args["k"]],
                "hint": "Notes are what agents wrote, not evidence; open their pointers with atlas_open(ptr_id=...)."}
    text_matched = body.pop("text_matched", False)
    payload = {**header, **body}
    if payload.get("hits") and payload.get("terms_found_nowhere"):  # before anything is cut, so that a full reply says it too
        payload["hint"] += LOST_TERMS
    if _excess(payload, MAP_BUDGET, rid) > 0:
        payload["truncated"] = True
        for _ in _shed(payload):
            if _excess(payload, MAP_BUDGET, rid) <= 0:
                break
    parsed, deadline = ({}, {}), time.monotonic() + REFINE_WAIT_S
    for _ in range(MEDIA_LOOKS if view == "search" else 0):
        answer = copy.deepcopy(payload)
        media_failed = _add_media(answer, daemon, bundle, args, rid, text_matched, functools.partial(_moments, daemon, bundle, args, deadline))
        if asked and view == "search" and args["modality"] == "pdf" and not answer.get("hits") and not media_failed \
                and not answer.get("media", {}).get("found") and not answer.get("media_omitted") and _pdf_text_match(bundle, args["query"]):
            recovery = "No PDF pages matched. Matching extracted `.pdf.txt` files exist. Repeat this query with modality=\"text\"."
            answer["hint"] = (answer["hint"] + " " + recovery) if "media_not_indexed" in answer.get("hint", "") else recovery
        answer = _enrich_code(answer, bundle, args, rid, parsed)
        _hint_at_sheets(answer, rid)
        with daemon.fence:  # no secret is noted between the last look and the answer
            now = _require_current(daemon, bundle, records=not asked, stats=stats, cited=[
                m["source_id"] for m in answer.get("media", {}).get("found", ())])
            if args["modality"] in ("text", "code", "config") or (
                    now.media_obs is bundle.media_obs and _media_rev(now) == _media_rev(bundle)):
                _recheck_hints(daemon, now, answer)
                return answer  # an eligible empty answer is retried too: media may have appeared meanwhile
        bundle = now._replace(traces=bundle.traces)  # of the same generation: only its media, not `stats`, are looked up again
    _require_current(daemon, bundle, records=not asked or view == "notes")
    if view == "search":
        raise ToolError("media_changed")
    return payload


def _is_utf8(data: bytes) -> bool:
    try:
        data.decode("utf-8")
    except UnicodeDecodeError:
        return False
    return True


def _continuation(bundle: Any, p: Any, window: Any, size: int) -> dict[str, Any]:
    """Where to go on from a text that is not whole: the nearest passages of the file that hold something before and after it,
    and where in the file or page the text after it begins."""
    derived = atlas.snapshot.is_derived_pointer(p)
    place = lambda q: (q.utf8_start, q.utf8_end) if derived else (q.byte_start, q.byte_end)
    units = [bundle.pin.pointers[u] for u in sorted(map(int, bundle.pin._generation.source_to_units[p.source_id]))]
    if not derived:
        units.sort(key=place)
    here = next(i for i, q in enumerate(units) if q.unit_id == p.unit_id)
    elsewhere = lambda q: derived and q.locator != p.locator
    before = next((q for q in units[:here][::-1] if elsewhere(q) or place(q)[0] < window.start), None)
    after = next((q for q in units[here + 1:] if elsewhere(q) or place(q)[1] > window.end), None)
    name = lambda q: q and make_ptr_id(bundle.cursor, q.unit_id)
    return {"previous_ptr_id": name(before), "next_ptr_id": name(after),
            "next_utf8_start" if derived else "next_byte_start": window.end if window.end < size else None}


def _nav(page: int, count: int, pointer: Any) -> dict[str, Any]:
    """The pages before and after `page`, counted from 0; `pointer` names the pointer of a page, if it has one."""
    name = lambda n: pointer(n) if 0 <= n < count else None
    return {"page_index": page, "page_count": count, "previous_page_ptr_id": name(page - 1), "next_page_ptr_id": name(page + 1)}


def _on_page(bundle: Any, source_id: str, page: int) -> list[Any]:
    """The passages of one page of a PDF, in order. A page without text has none."""
    units = (bundle.pin.pointers[u] for u in sorted(map(int, bundle.pin._generation.source_to_units[source_id])))
    return [q for q in units if q.locator == f"pdf:page={page}"]


def _page_picture(bundle: Any, sid: str, page: int) -> str | None:
    """The media pointer of a page of an indexed PDF. None unless the list of media files is of this generation and names
    exactly the bytes that were indexed, and if the file is withheld or a secret was found in the picture of that page."""
    census, store, locator = bundle.media_census, bundle.media_obs, f"pdf:page={page}"
    source = census and census.sources.get(sid)
    if not source or store is None or atlas.snapshot.is_withheld_path(sid) or _is_secret_path(sid):
        return None
    if (source.source_id, source.modality, source.raw_sha256, census.generation) != (
            sid, "pdf", (bundle.pin.source_obs.get(sid) or {}).get("content_sha256"), bundle.generation):
        return None
    try:
        if census.resolve(source.pointer) != source or store.pixel_inspection(census, sid, locator) == "secret":
            return None
    except ValueError:  # not current any more, or what was read is of another generation
        return None
    return _media_ptr(source, locator)


def _page_nav(bundle: Any, p: Any, count: int) -> dict[str, Any]:
    """As `_nav`, with the first passage of each neighbour, or the picture of one that has no text."""
    def lead(n: int) -> str | None:
        passage = next(iter(_on_page(bundle, p.source_id, n)), None)
        return make_ptr_id(bundle.cursor, passage.unit_id) if passage else _page_picture(bundle, p.source_id, n)

    return _nav(atlas.extract.parse_locator(p.locator)[1], count, lead)


def _recheck_pictures(now: Any, told: Iterable[tuple[Any, Mapping[str, Any]]]) -> None:
    """Refuse an answer that leads to a page by its picture unless `now`, what is served at the end, leads there in the same way:
    the file, its place in the list of media and what was found on the page are all looked at again. `told` has each passage
    with its `page_nav`. A change of other media does not matter, nor does any to an answer that names only passages."""
    for p, nav in told:
        if any(str(ptr_id).startswith("mptr:") for ptr_id in nav.values()) and _page_nav(now, p, nav["page_count"]) != nav:
            raise ToolError("media_changed", source_id=p.source_id)


def _following(bundle: Any, args: Mapping[str, Any], p: Any) -> list[list[Any]]:
    """The passages of each page that may be returned after the one of `p`, up to the first page without any."""
    if args["max_pages"] == 1:
        return []
    if not getattr(p, "locator", "").startswith("pdf:"):
        raise _no_pages("it applies to the text of a PDF only")
    page = atlas.extract.parse_locator(p.locator)[1]
    pages = (_on_page(bundle, p.source_id, page + n) for n in range(1, args["max_pages"]))
    return list(itertools.takewhile(bool, pages))


def _next_paragraphs(bundle: Any, p: Any) -> tuple[list[Any], list[list[Any]] | None]:
    """The other passages of the paragraph of `p` in a Word file, None for each that is retired or damaged but still says that it
    is one (see `_is_whole`), and those of each paragraph that may be told after it, up to the first that holds one not certified,
    withheld, retired or damaged. What the document has there is for `Daemon.derived_part` to say. None for the latter while the
    file's passages have not all been judged: then nobody knows."""
    from ._open_guard import EVERY_PART

    pin = bundle.pin

    def named(u: int) -> Any | None:
        try:
            q = pin.pointers[u]
            return q if u in pin.active_set and (q.unit_id, q.source_id) == (u, p.source_id) and isinstance(q.locator, str) else None
        except (AttributeError, LookupError, TypeError):  # there is no such record, or it is not one of a passage
            return None

    uids = list(map(int, pin._generation.source_to_units[p.source_id]))  # in the order of the text, as they were certified
    if p.unit_id not in uids:
        return [], None
    at = uids.index(p.unit_id)

    def beside(some: Iterable[int]) -> list[Any]:
        found = []
        for u in some:
            with contextlib.suppress(LookupError, TypeError):
                if getattr(pin.pointers[u], "locator", None) == p.locator:
                    found.append(named(u))
                    continue
            break
        return found

    before, after = beside(reversed(uids[:at])), beside(uids[at + 1:])
    if (withheld := (bundle.withheld or {}).get(p.source_id)) is None:
        return [*before, *after], None
    told = []
    rest = itertools.groupby(map(named, uids[at + 1 + len(after):]), lambda q: q and q.locator)
    for locator, units in itertools.islice(rest, MAX_OPEN_PARAGRAPHS):  # one more than fit, so that it can be named
        units = list(units)
        if locator is None or withheld & {locator, EVERY_PART} or not all(q.unit_id in bundle.clean_units for q in units):
            break
        told.append(units)
    return [*before, *after], told


def _is_whole(p: Any, beside: Iterable[Any], text: bytes) -> bool:
    """Whether `p` and the passages `beside` it (`_next_paragraphs`) are all in order and exactly the `text` of their paragraph."""
    of, reached = lambda q: (q.source_id, q.locator, q.file_sha256, q.extractor_spec_sha256), 0
    try:
        for q in sorted((p, *beside), key=lambda q: q.utf8_start):
            atlas.extract._check_span(text, q.utf8_start, q.utf8_end, q.derived_span_sha256)
            if of(q) != of(p) or q.utf8_start > reached:
                return False
            reached = max(reached, q.utf8_end)
    except (AttributeError, TypeError, atlas.extract.SpanVerificationError):  # one is None, or says nothing of its place
        return False
    return reached == len(text)


def _add_paragraphs(answer: dict[str, Any], bundle: Any, p: Any, after: Iterable[Any], listed: Sequence[Sequence[Any]],
                    room: int) -> tuple[list[Sequence[Any]], Sequence[Any]]:
    """Put as many of the paragraphs of `after` (`Daemon._paragraphs_after` of those `listed`) into the answer about the one of `p`
    as fit: whole ones, in up to `room` more characters, together with where to go on. Each is verified when it is taken from
    there, so none is taken after the first that does not fit. Nothing is added if not even where to go on fits. Returns the
    passages of each paragraph that was added, and all those of the one that is only named."""
    place = lambda q: atlas.extract.parse_locator(q.locator)[1]
    records, told, fits, after = [], [], None, iter(after)

    def larger(records: list[Any], last: Any, lead: Any, reason: str) -> dict[str, Any] | None:
        more = {**({"following_paragraphs": records} if records else {}), "para_nav": {
            "paragraph_index": place(p), "last_paragraph_index": place(last),
            "next_ptr_id": make_ptr_id(bundle.cursor, lead.unit_id) if lead else None, "stop_reason": reason}}
        return more if _excess({**answer, **more}, PARAGRAPHS_BUDGET, LONGEST_ID) <= 0 else None

    while True:  # what is told of the next one is what holds if it stays out
        found = next(after, None)
        text, units = found or (b"", ())
        paragraph = text.decode("utf-8")
        reason = "withheld_neighbor" if found is None else "end" if not units else (
            "paragraph_limit" if len(told) + 1 == MAX_OPEN_PARAGRAPHS else "char_limit" if len(paragraph) > room else "byte_limit")
        lead = units[0] if units else None
        if (more := larger(records, told[-1][0] if told else p, lead, reason)) is None:
            break
        fits = more, told, units
        if reason != "byte_limit":
            break
        records = [*records, {
            "ptr_id": make_ptr_id(bundle.cursor, lead.unit_id), "locator": _where(lead), "utf8_start": 0, "utf8_end": len(text),
            "extractor_spec_sha256": lead.extractor_spec_sha256, "derived_span_sha256": hashlib.sha256(text).hexdigest(),
            "text": paragraph}]
        # Too long with the name of what is listed next: nobody needs that verified. If nothing is, asking for it verifies nothing.
        then = listed[len(told) + 1][0] if len(told) + 1 < len(listed) else None
        if larger(records, lead, then, "end" if then is None else
                  "paragraph_limit" if len(told) + 2 == MAX_OPEN_PARAGRAPHS else "byte_limit") is None:
            break
        told, room = [*told, units], room - len(paragraph)
    if fits is None:
        return [], ()
    answer.update(fits[0])
    return fits[1:]


def _no_pages(why: str) -> ToolError:
    return ToolError("invalid_arguments", argument="max_pages", expected=f"an integer from 1 to {MAX_OPEN_PAGES}", reason=why)


def _render_retry(kind: str) -> str:
    if kind == "video":
        return ("Video rendering is unavailable for a whole file, or for a moment that is no completely checked keyframe. Open the same ptr_id "
                "without render, or call atlas_map(modality=\"video\", query=\"<exact source_id>\") and use a returned eligible interval "
                "(video:t=<start>..<end>) or checked keyframe with render=true.")
    return f"{kind.capitalize()} rendering is unavailable. Open the same ptr_id without render for available transcript and sound activity."


def _refusal(exc: Exception, sid: str, *, passage: Any = None, kind: str = "") -> ToolError:
    """A refusal of the parts that read media, as a tool tells it. What they say of a file never quotes it."""
    reason = getattr(exc, "reason", "verification_failed")
    detail = str(exc).partition(": ")[2]
    hint = VIDEO_HINTS.get(reason) if kind == "video" else None
    if reason == "visual_uninspected_pixels":
        consent = "Only request unchecked pixels with allow_uninspected_visual=true if explicitly authorized."
        if kind == "pdf" and passage is not None:
            hint = ("Pixels have not been checked for credentials. Open the same ptr_id without render for verified page text. " + consent)
        elif kind == "pdf":
            hint = ("Pixels have not been checked for credentials. Open the same ptr_id without render for available observations, or "
                    "call atlas_map for a text pointer. " + consent)
        elif kind == "video":
            hint = ("Some video tiles could not be fully checked for credentials. Open the same pointer without render for available "
                    "observations, or try a shorter measured interval. " + consent)
        elif kind == "image":
            hint = ("Pixels have not been checked for credentials. Retry after inspection completes, or open the same ptr_id without "
                    "render for available recognized observations. " + consent)
    return ToolError(reason, source_id=sid, **({"detail": detail} if detail else {}), **({"hint": hint} if hint else {}))


def _page_signature(store: Any, source: Any, page: int) -> str | None:
    """The signature that was kept of a page of exactly these bytes, `unknown` if it could not be made. None if there is none:
    signatures are kept by file name, so without the note that the page of these very bytes was read, one may be of others."""
    progress = store.page_progress.get(source.source_id) if source else None
    if not progress or tuple(progress[:2]) != source[1:3] or page not in progress[2]:
        return None
    return store.page_sig_hints.get(source.source_id, {}).get(str(page))


def _open_media(daemon: Any, bundle: Any, args: Mapping[str, Any], session: str, rid: Any) -> dict[str, Any] | Pictured:
    """An image, a sound, a video or a page of a PDF: its picture, its notes and links as they are in the file now, or what was
    recognized or said in it. Every answer is about exactly the bytes that the index or the list of media files names."""
    from . import visual_open
    from .media_obs import _touches, current_specs, resolve_endpoint

    census, store, passage, page, read_by, stats = bundle.media_census, bundle.media_obs, None, None, current_specs(), daemon.stats
    if args["ptr_id"].startswith("mptr:"):
        if (match := _MEDIA_PTR.fullmatch(args["ptr_id"])) is None or census is None:
            raise ToolError("invalid_pointer")
        try:
            source = census.resolve(match[1])
        except ValueError as exc:
            reason = getattr(exc, "reason", "invalid_pointer")
            raise ToolError(reason, hint=HINTS["stale_media_pointer"] if reason == "stale_media_pointer" else HINTS["invalid_pointer"]) from None
        sid, sha256, kind, page = source.source_id, source.raw_sha256, source.modality, match[3] and int(match[3])
        if match[2] and match[2].partition(":")[0] != kind or kind == "pdf" and page is None:
            raise ToolError("invalid_pointer", source_id=sid, hint="name one page of a PDF: mptr:...#pdf:page=0" if kind == "pdf" else
                            HINTS["invalid_pointer"])
        locator = match[2] or kind
    else:
        passage = _resolve(bundle, args["ptr_id"])
        sid, locator = passage.source_id, getattr(passage, "locator", "")
        if locator.startswith("pdf:"):
            kind, page = "pdf", atlas.extract.parse_locator(locator)[1]
        elif args["render"]:
            raise ToolError("visual_unsupported_type", source_id=sid)
        else:
            raise ToolError("semantic_unsupported_type", source_id=sid)
        sha256 = (bundle.pin.source_obs.get(sid) or {}).get("content_sha256")
        source = census and census.sources.get(sid)
        source = source if source and source.raw_sha256 == sha256 else None
    if atlas.snapshot.is_withheld_path(sid) or _is_secret_path(sid):
        raise ToolError("secret_refused", reason="the file name looks like a credential")
    span = video_span(locator) if kind == "video" else None
    shards = store.span_shards(source, span, read_by[2]) if span else None
    if kind == "video" and ".." in locator and not shards:  # it may have been measured by something else, or never
        raise ToolError("invalid_pointer", source_id=sid, reason="there is no current measurement of all of this part of the video")
    moment = video_moment(locator) if kind == "video" and args["render"] else None
    looked_at = span if moment is None else (moment, moment + 1)  # the part of a video that may be shown
    keyframe = None if moment is None else daemon.shown_keyframe(bundle, source, locator)
    if args["render"] and kind not in ("image", "pdf") and not span and not keyframe:
        if looked_at and (store.pixel_inspection(census, sid, f"video:t={looked_at[0]}..{looked_at[1]}") == "secret" or daemon.is_secret(source, looked_at)):
            raise ToolError("secret_refused", source_id=sid)
        raise ToolError("visual_unsupported_type", source_id=sid, hint=_render_retry(kind))
    if args["verify_semantic"] and kind != "pdf":
        raise ToolError("semantic_unsupported_type", source_id=sid)

    def verdict(now: Any) -> str | None:
        """What was found in the pixels of exactly these bytes. A secret counts whatever the caller allows."""
        listed = now.media_census and now.media_census.sources.get(sid)
        return now.media_obs.pixel_inspection(now.media_census, sid, locator) if listed and listed.raw_sha256 == sha256 else None

    allowed = {"inspection": verdict(bundle), "full_page_inspected": verdict(bundle) == "clean",
               "allow_uninspected_visual": args["allow_uninspected_visual"]}

    pdf_job = None

    def on_pdf_thread(act: Any, *more: Any, **named: Any) -> Any:
        nonlocal pdf_job
        job = daemon.pdf.submit(act, *more, **named)
        try:
            return job.result(PDF_WAIT_S)
        except TimeoutError:
            if not job.cancel() and not job.done():
                pdf_job = job
            raise ToolError("busy", hint="the index is being updated; retry shortly") from None

    parts = {"video": ("video_keyframe", "video_transcript"), "audio": ("audio_transcript",)}
    spoken_by = {"audio_transcript": read_by[1], "video_transcript": store.spoken_spec(source, read_by[1]) if source and kind == "video" else None}
    at = lambda r: r["extractor_spec"] == spoken_by.get(r["modality"], r["extractor_spec"]) and (
        r["modality"] in parts["video"] and _touches(r["locator"], span) if span else r["locator"] == locator or r["modality"] in parts.get(locator, ()))
    if span and args["render"] and span[1] - span[0] > visual_open.MAX_VIDEO_RENDER_MS:
        raise ToolError("visual_interval_too_long", source_id=sid, subwindow_ptr_ids=[])  # a refusal vouches for no other pointer
    when = lambda r: r["metadata"].get("time_s", r["metadata"].get("start_ms", 0) / 1000)
    here = lambda held: sorted((r for i in held.source_index.get(sid, ()) if at(r := held.observations[i])),
                               key=lambda r: (when(r), r["modality"])) if source else []
    records, told = here(store), lambda held: [(r["obs_id"], r["metadata"]) for r in here(held)]
    if locator.startswith("audio:") and not records:  # a range nobody transcribed, or whose transcript was withdrawn
        raise ToolError("stale_media_pointer", source_id=sid, reason="there is no current transcript of this range")
    objects = [o for r in records if r["modality"] == "pdf_annot_link" for o in r["semantic_objects"]]
    picture = count = sheet = None
    tiles: tuple[str, ...] = ()

    def read_whole(stream: Any) -> None:
        """Everything but the picture of an image. The bytes are read only once there is a place among the few files held in
        memory at a time, and are gone before that place is given to another request."""
        nonlocal picture, count
        slot = visual_open.visual_slot()
        slot.__enter__()
        release_lock, released = threading.Lock(), False

        def release_slot_once() -> None:
            nonlocal released
            with release_lock:
                if released:
                    return
                released = True
            slot.__exit__(None, None, None)

        try:
            raw = stream.read(visual_open.MAX_INPUT_BYTES + 1)
            try:
                if hashlib.sha256(raw).hexdigest() != sha256:
                    raise visual_open.VisualOpenError("stale_source")
                if args["render"]:
                    picture, count = on_pdf_thread(daemon.render_page, sid, raw, page, args["dpi"], sha256,
                                                   page_signature=_page_signature(store, source, page), **allowed)
                if args["verify_semantic"] or not args["render"]:
                    for digest in dict.fromkeys(o["value_digest"] for o in objects):
                        on_pdf_thread(visual_open.verify_pdf_semantic_objects, raw, page, digest)
            finally:
                del raw
        finally:
            if pdf_job is None:
                release_slot_once()
            else:
                pdf_job.add_done_callback(lambda _f: release_slot_once())  # its arguments still own the container bytes

    try:
        if atlas.chunk.is_excluded_relpath(daemon.root, sid):
            raise FileNotFoundError
        with daemon.media_file(sid) as (stream, size):
            if args["render"] and kind == "image":
                picture = visual_open.render_image(sid, stream, size, raw_sha256=sha256, **allowed)
            elif args["render"] and span:  # the process that decodes it checks for itself that it has this very file
                with visual_open.visual_slot():
                    picture, sheet, tiles = daemon.show_video(bundle, source, *span, inspection=allowed["inspection"],
                                                              allow_uninspected_visual=args["allow_uninspected_visual"])
            elif args["render"] and keyframe:
                with visual_open.visual_slot():
                    picture, sheet = daemon.show_keyframe(bundle, source, keyframe)
            elif kind == "video":  # never held whole
                if size > visual_open.MAX_VIDEO_BYTES:
                    raise visual_open.VisualOpenError("visual_video_too_large")
                if visual_open.stream_digest(stream, size, daemon.root / sid) != sha256:
                    raise visual_open.VisualOpenError("stale_source")
            elif size > visual_open.MAX_INPUT_BYTES:
                raise visual_open.VisualOpenError("visual_input_too_large", "file is over 64 MiB")
            else:
                read_whole(stream)
    except visual_open.VisualOpenError as exc:
        if exc.reason != "stale_source":
            raise _refusal(exc, sid, passage=passage, kind=kind) from None
        daemon.suspect(sid)
        raise ToolError("stale_source", source_id=sid, reason="changed") from None
    except FileNotFoundError:
        daemon.suspect(sid)
        raise ToolError("stale_source", source_id=sid, reason="missing") from None
    except (OSError, ValueError) as exc:
        raise ToolError("source_unavailable", source_id=sid, reason=type(exc).__name__) from None
    whole = bool(source and kind == "pdf" and store.has_complete_semantic_observations(*source[:3], locator))
    if args["verify_semantic"] and not objects and not whole:  # that there are none is said only of a page of which all is kept
        raise ToolError("semantic_not_read", source_id=sid)

    about = {"gen_cursor": bundle.cursor, "ptr_id": args["ptr_id"], "source_id": sid, "locator": f"{sid}#{locator}", "modality": kind,
             "file_sha256": sha256, "raw_sha256": sha256, "verified": True, "trust_tier": "derived_untrusted",
             **({"occurrence_id": source.occurrence_id, "media_rev": census.media_rev} if source else {})}
    if span:
        about |= _measured(daemon, store, source, span)
        about["window_nav"] = _window_nav(daemon, census, store, source, span, read_by[2])
    if picture is not None:
        about["render"] = {**(sheet or {"effective_dpi": picture.effective_dpi}),
                           **{k: getattr(picture, k) for k in ("width", "height", "png_sha256", "quantized", "pixels")}}
        if kind == "pdf":
            about["page_nav"] = _page_nav(bundle, passage, count) if passage else _nav(
                page, count, lambda n: _media_ptr(source, f"pdf:page={n}"))
    if args["verify_semantic"] or objects and picture is None:
        about["semantic_objects"] = [{k: _safe(v, sid) if isinstance(v, str) and k != "value_digest" else v for k, v in o.items()} for o in objects]
        about |= {} if whole else {"semantic_objects_incomplete": True}
    if picture is None and not args["verify_semantic"]:
        about |= _recognized(records, max(1, min(16000, args["max_chars"])), sid, kind)
        if kind == "audio":
            about |= _heard(daemon, store, source, about["observations"])
            if rest := records[len(about["observations"]):]:
                about["next_ptr_id"] = _media_ptr(source, rest[0]["locator"])
        elif kind == "video":
            about |= _said_in(store.video_entry(source), spoken_by["video_transcript"])
            if locator == "video":
                about["temporal_overview"] = _temporal_overview(daemon, census, store, source, read_by[2])
            if rest := records[len(about["observations"]):]:
                start = max((video_span(rest[0]["locator"]) or (0, 0))[0], span[0] if span else 0)
                ends = [min(b, span[1]) if span else b for a, b in store.video_spans(source) if a <= start < b]
                about |= {"next_ptr_id": _media_ptr(source, f"video:t={start}..{ends[0]}")} if ends and store.span_shards(
                    source, (start, ends[0]), read_by[2]) else {}
            if span:
                long = span[1] - span[0] > visual_open.MAX_VIDEO_RENDER_MS
                if long:
                    about |= _subwindows(daemon, census, store, source, span, read_by[2])
                hidden = not about["subwindow_ptr_ids"] if long else _video_barred(daemon, census, store, source, *span)
                about["hint"] = "Measured, recognized and transcribed, not verified." + ("" if hidden else (
                    " Look at " + ("one of `subwindow_ptr_ids`" if long else "the same ptr_id") + " with render=true before you rely on it."))
                about |= {"pixels": "withheld"} if hidden else {"open_hint": "render=true on one of `subwindow_ptr_ids`" if long else "render=true"}
    answer = about if picture is None else Pictured(about, picture.png)
    if picture is not None:
        try:
            visual_open.verify_visual_frame_budget(_reply(rid, result=_result_blocks(answer)))
        except visual_open.VisualOpenError as exc:
            raise _refusal(exc, sid, passage=passage, kind=kind) from None

    def released() -> None:
        """The last look: what this answer was made from, and by, is still what is served, and no secret was found in it
        meanwhile. All pictures of a part of a video are in `span`, so that asking about it asks about each of their times."""
        now = _require_current(daemon, bundle, media=True, stats=stats, cited=(sid,))
        policy = lambda b: b.media_obs and b.media_obs.policy_digest
        if picture is not None and (verdict(now) == "secret" or looked_at and daemon.is_secret(source, looked_at, tiles)):
            raise ToolError("secret_refused", source_id=sid)
        if (policy(now), current_specs()) != (policy(bundle), read_by) or source and not now.media_census.is_active(*source[:3]) or (
                now.media_obs is not store and any(r not in told(now.media_obs) for r in told(store))):  # replaced; more is no harm
            raise ToolError("media_changed", source_id=sid)
        if span and now.media_obs.span_shards(source, span, read_by[2]) != shards:
            raise ToolError("media_changed", source_id=sid)
        if picture is not None and moment is not None and daemon.shown_keyframe(now, source, locator) != keyframe:
            raise ToolError("media_changed", source_id=sid)
        if ("temporal_overview" in about or "window_nav" in about) and now.media_obs.video_spans(source) != store.video_spans(source):
            raise ToolError("media_changed", source_id=sid)
        for item in about.get("temporal_overview", {}).get("salient_windows", ()):
            if not now.media_obs.span_shards(source, (item["start_ms"], item["end_ms"]), read_by[2]):
                raise ToolError("media_changed", source_id=sid)
            if _video_barred(daemon, now.media_census, now.media_obs, source, item["start_ms"], item["end_ms"]):
                item.pop("open_hint", None)
                item["pixels"] = "withheld"
        if "window_nav" in about and (fresh_nav := _window_nav(daemon, now.media_census, now.media_obs, source, span, read_by[2])) != about["window_nav"]:
            if picture is not None:
                raise ToolError("media_changed", source_id=sid)
            about["window_nav"] = fresh_nav
        if span and "subwindow_ptr_ids" in about:
            about.pop("subwindows_omitted", None)
            about.update(_subwindows(daemon, now.media_census, now.media_obs, source, span, read_by[2]))
        if span and about.get("open_hint") and (not about["subwindow_ptr_ids"] if "subwindow_ptr_ids" in about
                                                else _video_barred(daemon, now.media_census, now.media_obs, source, *span)):
            about.pop("open_hint", None)
            about.update({"pixels": "withheld", "hint": "Measured, recognized and transcribed, not verified."})
        if passage and "page_nav" in about:
            _recheck_pictures(now, [(passage, about["page_nav"])])

    try:  # who looked at the page of a passage was not given its text
        keys = [] if passage else [resolve_endpoint(census, store, args["ptr_id"], read_by)[0]]
    except ValueError:  # a place of which nothing was read cannot be recorded, opened or not
        keys = []
    with daemon.fence:  # nothing is published from here on. The history of use is of text only
        released()
        daemon.credit_open(bundle.generation, keys, session)
    return answer


def _temporal_overview(daemon: Any, census: Any, store: Any, source: Any, temporal_spec: str) -> dict[str, Any]:
    from . import temporal, visual_open

    state, spans = store.video_temporal_state(source, temporal_spec), store.video_spans(source)
    rows = daemon.video_rows(store, source) if spans else None
    salient = [{"ptr_id": _media_ptr(source, f"video:t={w.start_ms}..{w.end_ms}"), "start_ms": w.start_ms, "end_ms": w.end_ms,
                "signals": [*w.signals], **({"pixels": "withheld"} if _video_barred(daemon, census, store, source, w.start_ms, w.end_ms)
                                            else {"open_hint": "render=true"})}
               for w in (temporal.salient_overview(rows, k=4) if rows is not None and temporal.is_observed(rows) else ())
               if w.end_ms - w.start_ms <= visual_open.MAX_VIDEO_RENDER_MS and store.span_shards(source, (w.start_ms, w.end_ms), temporal_spec)]
    return {"duration_ms": state["duration_ms"] if state else None, "complete": bool(state and state["complete"]),
            "measured_spans_ms": [[a, b] for a, b in spans], "salient_windows": salient}


def _window_nav(daemon: Any, census: Any, store: Any, source: Any, span: tuple[int, int], temporal_spec: str) -> dict[str, str | None]:
    from . import visual_open

    spans, step = store.video_spans(source), min(visual_open.MAX_VIDEO_RENDER_MS, max(1000, span[1] - span[0]))

    def neighbor(forward: bool) -> str | None:
        at = span[1] if forward else span[0]
        for _ in range(4):
            seg = next(((a, b) for a, b in (spans if forward else reversed(spans)) if (b > at if forward else a < at)), None)
            cand = seg and ((ca := max(at, seg[0]), min(seg[1], ca + step)) if forward else (max(seg[0], (cb := min(at, seg[1])) - step), cb))
            if not cand or cand[0] >= cand[1]:
                return None
            if store.span_shards(source, cand, temporal_spec) and not _video_barred(daemon, census, store, source, *cand):
                return _media_ptr(source, f"video:t={cand[0]}..{cand[1]}")
            at = cand[1] if forward else cand[0]
        return None

    return {"previous_ptr_id": neighbor(False), "next_ptr_id": neighbor(True)}


def _subwindows(daemon: Any, census: Any, store: Any, source: Any, span: tuple[int, int], temporal_spec: str) -> dict[str, Any]:
    """Pointers to parts of a measured part of a video that are short enough to be shown, each of which can be opened."""
    from .temporal import subwindows

    parts = [part for part in subwindows(*span, [span])
             if store.span_shards(source, part, temporal_spec) and not _video_barred(daemon, census, store, source, *part)]
    return {"subwindow_ptr_ids": [_media_ptr(source, f"video:t={a}..{b}") for a, b in parts[:MAX_SUBWINDOWS]],
            **({"subwindows_omitted": len(parts) - MAX_SUBWINDOWS} if len(parts) > MAX_SUBWINDOWS else {})}


def _measured(daemon: Any, store: Any, source: Any, span: tuple[int, int]) -> dict[str, Any]:
    """What was measured in a part of a video, beside the seconds around it."""
    from . import temporal

    about: dict[str, Any] = {"start_ms": span[0], "end_ms": span[1]}
    around = temporal.BASELINE_ROWS * temporal.ROW_MS
    if (rows := daemon.video_rows(store, source, max(0, span[0] - around), span[1] + around)) is None:
        raise ToolError("media_changed", source_id=source.source_id)
    ends = rows["start_ms"].astype("i8") + rows["duration_ms"]
    i, j = int((ends <= span[0]).sum()), int((rows["start_ms"] < span[1]).sum())
    if not temporal.is_observed(rows[i:j]):
        raise ToolError("invalid_pointer", source_id=source.source_id, reason="nothing could be seen or heard in this part of the video")
    signals, base = temporal.describe(rows, i, j)
    return {**about, "signals": [*signals], "baseline_ms": [*(base or ())],
            "coverage": round(float((rows["flags"][i:j] & temporal.FLAG_GAP == 0).mean()), 3)}


def _recognized(records: Sequence[Mapping[str, Any]], room: int, sid: str, kind: str) -> dict[str, Any]:
    """What was recognized at one place, in up to `room` characters."""
    out, cut = [], False
    for r in records:
        spoken = r["modality"] in ("audio_transcript", "video_transcript")
        if spoken and room <= 0:
            cut = True
            break
        text = _safe(r["text_excerpt"], sid)
        cut, room, text = cut or len(text) > room or bool(r["metadata"].get("excerpt_truncated")), max(0, room - len(text)), text[:room]
        out.append({"kind": r["modality"], **({"locator": r["locator"], "time": _spoken_at(r)} if spoken else {}), "text": text,
                    **({"acoustic_occurrences": r["acoustic_occurrences"]} if r["modality"] == "audio_activity" else {}),
                    **{k: r["metadata"][k] for k in ("ocr_status", "duration_s", "ambiguous_occurrences", "transcript_text", "abstention",
                                               "stt_status", *(("time_s",) if r["modality"] == "video_keyframe" else ())) if k in r["metadata"]}})
    if kind == "video":
        hint = ("Recognized, not verified text from indexed video keyframes, and what was said by a small speech model. atlas_map(modality=\"video\") "
                "names parts of a video whose pictures can be shown."
                if out else "Nothing was read of this video yet; retry later. Open the same ptr_id without render for keyframe observations.")
    elif kind == "audio":
        hint = "Recognized, not verified audio. Open the same ptr_id without render for available transcript and sound activity."
    else:
        hint = ("Recognized, not verified text: look at the picture with render=true before you rely on it." if out else
                "Nothing was read of this yet; retry later, or look at a picture with render=true.")
    return {"observations": out, "truncated": cut, "hint": hint}


def _said_in(entry: Mapping[str, Any] | None, spec: str | None) -> dict[str, Any]:
    """How much of what is said in a whole video was transcribed by `spec`, which is what does it now: what another one did counts for
    nothing. It is complete only if nothing is left to do and nothing was left out."""
    entry = entry if entry and entry["stt_spec"] == spec else {"stt_complete": False, "stt_gaps": []}
    gaps, count = entry["stt_gaps"], len(entry["stt_gaps"]) + entry.get("stt_gaps_omitted", 0)
    return {"transcript_verified": False, "transcript_complete": bool(entry["stt_complete"] and entry["audio_stream"] is not None and not count),
            **({"transcript_gaps": gaps[:MAX_GAPS], "transcript_gap_count": count} if count else {})}


def _heard(daemon: Any, store: Any, source: Any, told: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """What an answer about a recording says of its transcript. There is no picture of a sound to look at."""
    about, spoken = _transcription(daemon, store, source), any(o["kind"] == "audio_transcript" for o in told)
    hint = ("Transcribed by a small model, not verified: names and numbers may be misheard. Listen to the file at the time shown "
            "before you rely on it.") if spoken else {
        "complete": "No speech passed the acoustic gate in this recording (gate-skipped or quiet/mixed channels are not assessed by "
                    "STT; inspect the original recording if speech may be present).",
        "partial": "No usable transcript could be made of this recording; `gaps` tells why.",
        "pending": "This recording is still being transcribed; retry later.",
        "failed": "This recording is not being transcribed; `reason` tells why. One that could not be opened is tried again now and "
                  "then, and as soon as the file changes.",
        "disabled": "Transcription is switched off here (ATLAS_STT=off). Only where there is sound is known.",
        "model_missing": "The speech model is not on this computer, so only where there is sound is known. docs/MCP_SETUP.md "
                         "says how to add it.",
        "model_invalid": "The files of the speech model are not the expected ones, or not in their own folder on this computer, so "
                         "nothing is transcribed. docs/MCP_SETUP.md says how to add it.",
    }[about["stt_status"]]
    return {"transcription": about, "transcript_verified": False, "hint": hint}


def _as_indexed(daemon: Any, sid: str, sha256: Any, read: Any, suspect: Any = lambda sid: None) -> Any:
    """What `read` returns of a file, the first of `(content, its digest)`, if it is not excluded and that is `sha256`. A file that
    is not what was indexed any more is told to `suspect`."""
    def stale(reason: str) -> ToolError:
        suspect(sid)
        return ToolError("stale_source", source_id=sid, reason=reason)

    try:
        if atlas.chunk.is_excluded_relpath(daemon.root, sid):
            raise stale("excluded")
        content, digest = read()
    except FileNotFoundError:
        raise stale("missing") from None
    except OSError as exc:  # locked, replaced by a link, or its .gitignore cannot be read: nothing was read
        raise ToolError("source_unavailable", source_id=sid, reason=type(exc).__name__) from None
    except ValueError:  # a control or non-printing character in the file name
        raise ToolError("source_unavailable", source_id=sid, reason="unsupported_file_name") from None
    if digest != sha256:
        raise stale("changed")
    return content


def _raw(daemon: Any, bundle: Any, p: Any, suspect: Any = lambda sid: None) -> bytes:
    """The file of a passage, if it is still what was indexed."""
    def read() -> tuple[Any, Any]:
        raw = atlas.chunk._read_scanned_file(daemon.root / p.source_id, daemon.root, (daemon.index,), MAX_TEXT_BYTES,
                                             container=atlas.snapshot.is_derived_pointer(p))
        return raw, isinstance(raw, bytes) and hashlib.sha256(raw).hexdigest()

    return _as_indexed(daemon, p.source_id, (bundle.pin.source_obs.get(p.source_id) or {}).get("content_sha256"), read, suspect)


def _passage(daemon: Any, bundle: Any, p: Any, raw: bytes, following: Any = (), limit: int = 1, paragraphs: Any = None, *, recover: bool = False) -> tuple:
    """The text of `raw` that a passage is in, where it is there, and `Daemon.derived_part`'s account of the rest, once the
    passage is found to be exactly what was indexed. What of it is protected is for the caller to look at."""
    sid = p.source_id
    if atlas.snapshot.is_derived_pointer(p):  # the one page, paragraph or block of rows the pointer names, and its place among the secrets
        job, begun = (daemon.pdf.submit_book if p.locator.startswith("xlsx:") else lambda *a, **k: (daemon.pdf.submit(*a, **k), None))(
            daemon.derived_part, raw, p, bundle.generation, following, limit, paragraphs, recover=recover)
        try:
            if begun is not None and not begun.wait(XLSX_TURN_S):
                raise TimeoutError
            data, *rest = job.result(PDF_WAIT_S)
        except TimeoutError:
            job.cancel()
            raise ToolError("busy", hint="the index is being updated; retry shortly") from None
        except Exception as exc:  # any failure to reproduce the span refuses it
            _require_current(daemon, bundle)
            raise ToolError("verification_failed", source_id=sid, reason=getattr(exc, "reason", type(exc).__name__)) from None
        start, end = p.utf8_start, p.utf8_end
    else:
        data, rest, start, end = raw, (0, _secret_ranges(raw, sid), 0, (), frozenset(), None, None), p.byte_start, p.byte_end
    if hashlib.sha256(data[start:end]).hexdigest() != atlas.snapshot.pointer_content_sha256(p):
        raise ToolError("verification_failed", source_id=sid, reason="span_sha256_mismatch")
    return data, start, end, *rest


def atlas_open(daemon: Any, bundle: Any, args: dict[str, Any], session: str, rid: Any = LONGEST_ID) -> dict[str, Any]:
    from ._open_guard import is_clean_passage, project_intervals

    if not 1 <= args["max_pages"] <= MAX_OPEN_PAGES:
        raise _no_pages("out of range")
    if args["max_pages"] > 1 and (args["ptr_id"].startswith("mptr:") or args["render"] or args["verify_semantic"] or args["scope"] != "auto"):
        raise _no_pages("more than one page needs a p_... pointer and scope=\"auto\", without render or verify_semantic")
    p, semantic_docx = None, False
    if args["verify_semantic"] and not args["render"] and not args["ptr_id"].startswith("mptr:"):
        p = _resolve(bundle, args["ptr_id"])
        if getattr(p, "locator", "").startswith("docx:"):
            semantic_docx, args = True, {**args, "verify_semantic": False}
    if args["ptr_id"].startswith("mptr:") or args["render"] or args["verify_semantic"]:
        return _open_media(daemon, bundle, args, session, rid)
    p, limit = p or _resolve(bundle, args["ptr_id"]), max(1, min(16000, args["max_chars"]))
    if atlas.snapshot.is_withheld_path(p.source_id) or _is_secret_path(p.source_id):
        raise ToolError("secret_refused", reason="the file name looks like a credential")
    derived, sid, following = atlas.snapshot.is_derived_pointer(p), p.source_id, _following(bundle, args, p)
    raw = _raw(daemon, bundle, p, daemon.suspect)
    by_paragraph = args["scope"] == "auto" and derived and p.locator.startswith("docx:")
    beside, paragraphs = _next_paragraphs(bundle, p) if by_paragraph else ([], None)  # None: only the one opened is given
    data, start, end, at, protected, pages, more, withheld, after, recovery = _passage(
        daemon, bundle, p, raw, following, limit, paragraphs,
        recover=args["scope"] == "auto" and derived and p.locator.startswith(("pdf:", "xlsx:")))
    file_sha256, unit_sha256 = bundle.pin.source_obs[sid]["content_sha256"], atlas.snapshot.pointer_content_sha256(p)
    how = {"pdf": "page", "docx": "paragraph", "xlsx": "rows"}[atlas.extract.parse_locator(p.locator)[0]] if derived else "python" if sid.lower().endswith(".py") else (
        "prose" if modality_of(sid) == "text" else "unit")
    auto = args["scope"] == "auto"
    scope = _scope_open.resolve_scope(data, start, end, how) if auto else _scope_open.Scope("unit", start, end, True)
    if auto and not derived and how == "unit" and Path(sid).suffix.lower() in (".js", ".jsx", ".mjs", ".cjs", ".ts", ".tsx", ".rs", ".kt", ".kts"):
        from . import struct_code
        facts = struct_code.analyze(sid, data, deadline=time.perf_counter() + _scope_open.MAX_SCOPE_WORK_S)
        if facts is not None and (found := struct_code.enclosing(data, start, end, facts)) is not None:
            scope = found
    is_protected = lambda a, b: any(project_intervals(protected, [(a, b)]))
    if auto and not derived and scope.fallback_reason in ("no_enclosing_scope", "size_limit"):
        around = _scope_open.surround(data, start, end, limit)
        # Nobody chose what is around the passage, so where a part of it is withheld or not text the passage alone is given.
        if around != (start, end) and not is_protected(*around) and _is_utf8(data[slice(*around)]):
            scope = _scope_open.Scope("context", *around, False, scope.fallback_reason)
    # Everything that was chosen is judged, also what `max_chars` will cut off.
    if is_protected(at + scope.start, at + scope.end):
        # The passage alone is given instead only if no part of it is secret and all of it is UTF-8. Of a Word paragraph all is
        # secret, if any of it is. Nobody asked for the passage alone, so what only the guard of the index finds counts too.
        if (not auto or is_protected(at + start, at + end) or not _is_utf8(data[start:end])
                or not is_clean_passage(data, start, end)):
            if recovery is not None:
                answer = {"status": "redacted_preview", "verified": False, "partial": True, "ptr_id": args["ptr_id"],
                          "source_id": sid, "gen_cursor": bundle.cursor, "locator": _where(p), "redacted_preview": recovery,
                          "hint": "Protected content was omitted. Use an unaffected pointer for verified evidence."}
                _require_current(daemon, bundle)
                with daemon.fence:
                    now = daemon.current_bundle(0.0)
                    if now is None or (now.cursor, now.generation) != (bundle.cursor, bundle.generation) or not _is_same(
                            now, p, file_sha256):
                        raise ToolError("stale_cursor", current_cursor=now and now.cursor)
                return answer  # no text identity, following evidence, coaccess reinforcement, or exact-open credit
            raise ToolError("secret_refused", source_id=sid, reason="the text contains credential-like text")
        scope = _scope_open.Scope("unit", start, end, False, "withheld_neighbor")
    if by_paragraph and not _is_whole(p, beside, data):  # however much of it will be given, and whether or not anything follows
        raise ToolError("stale_cursor", current_cursor=bundle.cursor)
    header = None
    try:
        data[start:end].decode("utf-8")
        try:
            window, header = _scope_open.focus_window(data, scope, start, end, limit) if auto and scope.complete and not derived and modality_of(sid) == "code" else (
                _scope_open.clip(data, scope, start, end, limit), None)
        except UnicodeDecodeError:  # only something around the passage is in another encoding
            scope = _scope_open.Scope("unit", start, end, False, "parse_error")
            window = _scope_open.clip(data, scope, start, end, limit)
    except UnicodeDecodeError:  # a decoded copy would not be the file's exact text
        raise ToolError("non_utf8_span", source_id=sid, locator=_where(p), hint="read the file directly") from None
    lines = lambda a, b: (0, 0) if derived else _scope_open.line_range(data, a, b)
    first, last = lines(window.start, window.end)
    top, bottom = lines(scope.start, scope.end)
    complete = scope.complete and not window.truncated
    returned = {"locator": p.locator, "utf8_start": window.start, "utf8_end": window.end,
                "extractor_spec_sha256": p.extractor_spec_sha256} if derived else {"byte_start": window.start, "byte_end": window.end}
    changes = [e for e in _edges(bundle, "VERIFIED", (sid,)) if e["kind"] == "ooxml_track_changes"
               and _part(e["src"], e["detail"]) == p.locator] if derived else []
    redlines = [{k: v for k, v in _redline({sid: withheld}, e).items() if k != "locator"}
                for e in sorted(changes, key=lambda e: e["detail"]["part_idx"])]
    answer = {"gen_cursor": bundle.cursor, "ptr_id": args["ptr_id"], "source_id": sid,
              "locator": _where(p) if derived else f"{sid}:L{first}-L{last}", "unit_locator": _where(p), "file_sha256": file_sha256,
              "span_sha256": unit_sha256, "unit_span_sha256": unit_sha256,  # the first is its former name
              "returned_span_sha256": hashlib.sha256(window.text.encode("utf-8")).hexdigest(), "verified": True, "text": window.text,
              "scope": {"mode": args["scope"], "kind": scope.kind, "line_start": top, "line_end": bottom, "complete": complete,
                        "fallback_reason": scope.fallback_reason, **({"header": {
                            "line_start": lines(header.start, header.end)[0], "line_end": lines(header.start, header.end)[1],
                            "byte_start": header.start, "byte_end": header.end, "text": header.text,
                            "sha256": hashlib.sha256(data[header.start:header.end]).hexdigest()}} if header else {})},
              "returned_span": returned, "truncated": window.truncated, "total_chars": window.total_chars,
              "continuation": None if complete else _continuation(bundle, p, window, len(data)),
              **({"page_nav": _page_nav(bundle, p, pages)} if derived and how == "page" else {}),
              **(_sheets_around(bundle, p, pages) if derived and how == "rows" else {}),
              **({"track_changes": redlines[:MAX_REDLINES]} if redlines else {}),
              **({"more_track_changes": n} if (n := len(redlines) - MAX_REDLINES) > 0 else {})}
    if semantic_docx:
        answer |= {"semantic_verified": False,
                   "hint": "PDF annotation verification does not apply to DOCX. The returned document text was verified."}
    opened, room = [p], limit - len(window.text)
    for units, (text, begins) in zip(following, more) if following and complete else ():  # never a page behind one left out
        q, told = units[0], text.decode("utf-8")
        if not told.strip() or len(told) > room or is_protected(begins, begins + len(text)):
            break
        answer.setdefault("following_pages", []).append({
            "ptr_id": make_ptr_id(bundle.cursor, q.unit_id), "locator": _where(q), "utf8_start": 0, "utf8_end": len(text),
            "extractor_spec_sha256": q.extractor_spec_sha256, "derived_span_sha256": hashlib.sha256(text).hexdigest(),
            "text": told, "page_nav": _page_nav(bundle, q, pages)})
        opened, room = [*opened, q], room - len(told)
    checked = [*opened, *beside]  # all that the answer was made from or names; only what is in it counts as opened
    if after is not None and complete:
        added, named = _add_paragraphs(answer, bundle, p, after, paragraphs, room)
        opened = [p, *(units[0] for units in added)]
        checked = [p, *beside, *itertools.chain(*added), *named]
    told = [(q, page["page_nav"]) for q, page in zip(opened, (answer, *answer.get("following_pages", ()))) if "page_nav" in page]
    _recheck_pictures(_require_current(daemon, bundle), told)  # an answer that is refused here was never used
    daemon.buffer_coaccess(bundle.generation, sid, session, False)
    # That may have waited for the writer, and the writer may have published. Nothing comes between this and the reply.
    with daemon.fence:
        now = daemon.current_bundle(0.0)
        if now is None or now.cursor != bundle.cursor or args["ptr_id"].rpartition("_")[2] != str(p.unit_id) or not all(
                _is_same(now, q, file_sha256) for q in checked):
            raise ToolError("stale_cursor", current_cursor=now and now.cursor)
        _recheck_pictures(now, told)
        daemon.credit_open(bundle.generation, [endpoint_key(_unit_ref(bundle, q)) for q in opened], session)
        daemon.bundle.traces.buffer_coaccess(bundle.generation, sid, session=session)  # only what passed every check counts as used
    return answer


def _is_current(bundle: Any, item: Mapping[str, Any]) -> bool:
    """Whether the pointers that the history gives for a file match the current generation's active units."""
    active = [u for u in map(int, bundle.pin._generation.source_to_units.get(item["source_id"], ())) if u in bundle.pin.active_set]
    return bool(active) and item["ptr_ids"] != "unknown" and set(item["ptr_ids"]) == {make_ptr_id(bundle.cursor, u) for u in active}


def atlas_changes(daemon: Any, bundle: Any, args: dict[str, Any], session: str, rid: Any = LONGEST_ID) -> dict[str, Any]:
    """What changed. With `since`, `bundle` is not looked at and may be None: the folder is checked first."""
    since = args["since"].strip()
    if since:  # one that cannot be a cursor is refused before the folder is checked; whether it is still known is found after that
        try:
            parse_gen_cursor(since)
        except ValueError:
            what = "a ptr_id" if since.startswith(("p_", "mptr:")) else "not a gen_cursor"
            raise ToolError("invalid_arguments", argument="since", hint=f"that is {what}; pass the `gen_cursor` of an earlier atlas_map "
                            "reply, or \"\" for all kept history") from None
        # What the last check of the folder found may be a minute old, and "nothing changed" must be true now
        if (bundle := daemon.refresh_now()) is None:
            reason = getattr(daemon.refusal, "reason", "unavailable")
            if daemon.bundle is None and reason != "read_only":  # there is no index at all yet
                raise ToolError(**_not_ready(daemon, "atlas_changes", since))
            raise ToolError("refresh_incomplete", reason=reason, **({"hint": "this index is read-only and is not brought up to date: "
                            "compare the files yourself, such as with git diff"} if reason == "read_only" else {}))
    payload = bundle.journal.query_since(since, args["paths"])
    steps, cap = payload["transitions"], 64
    for kind in ("affected_notes", "affected_conflicts"):
        payload[kind] = list(dict.fromkeys(i for step in steps for i in step.get(kind, ())))
    payload["watch_state"] = daemon.watch_state()
    payload["hint"] = "Next time pass to_cursor as `since`. Pointers from before it are retired: get new ones from atlas_map." if (
        payload["history_status"] == "ok") else "Changes before to_cursor were not all seen: compare the files yourself."
    deliverable = lambda sid: not _is_secret_path(sid) and not atlas.snapshot.is_withheld_path(sid)
    for step in steps:  # withheld source names never carry an invitation to open their current pointers
        if step["current_ptr_ids"] != "unknown":
            for item in step["current_ptr_ids"]:
                if not deliverable(item["source_id"]):
                    item["ptr_ids"] = "unknown"
    last_live: dict[str, int] = {}
    for idx, step in enumerate(steps):
        for sid in (*step["added"], *(m["source_id"] for m in step["modified"])):
            last_live[sid] = idx
        for sid in step["removed"]:
            last_live.pop(sid, None)
    sha_for = lambda sid: (bundle.pin.source_obs.get(sid) or {}).get("content_sha256") if (
        payload["to_cursor"] == bundle.cursor and deliverable(sid)) else None
    stamped = [item for idx, step in enumerate(steps) for group in (
        step["modified"], () if step["current_ptr_ids"] == "unknown" else step["current_ptr_ids"])
        for item in group if last_live.get(item["source_id"]) == idx and sha_for(item["source_id"])]
    stamped += [m for m in (payload.get("summary") or {}).get("modified", ()) if sha_for(m["source_id"])]
    for item in stamped:
        item["file_sha256"] = sha_for(item["source_id"])
    if stamped and _excess(payload, CHANGES_BUDGET, rid) > 0:
        for item in stamped:
            item.pop("file_sha256", None)
    if current := [item for step in steps if step["current_ptr_ids"] != "unknown" for item in step["current_ptr_ids"]
                   if deliverable(item["source_id"]) and _is_current(bundle, item)]:
        plain = payload["hint"]
        payload["hint"] = ("Next time pass to_cursor as `since`. Open only entries marked current=true with atlas_open(ptr_id=...), or "
                           "Read those text files by source_id. Other pointers may be retired.")
        for item in current:  # and how much there is to read, counted in exactly the bytes that are served
            item["current"] = True
            sha256 = bundle.pin.source_obs[item["source_id"]]["content_sha256"]
            if atlas.chunk.container_kind(item["source_id"]) is None and (lines := bundle.line_count(item["source_id"], sha256)) is not None:
                item["lines"] = lines
        if _excess(payload, CHANGES_BUDGET, rid) > 0:  # none of this may cost a part of the history its place
            payload["hint"] = plain
            for item in current:
                for name in ("current", "lines"):
                    item.pop(name, None)
    if (over := _excess(payload, CHANGES_BUDGET, rid)) > 0:  # the newest steps stay; the summary covers all of them
        recent = steps[-16:]
        payload |= {"transitions": recent, "transitions_omitted": len(steps) - len(recent), "truncated": True, "hint":
                    "Cut to fit: long lists read \"unknown\" or are counted in `omitted`. Ask for less with paths=[...]."}
        over = _excess(payload, CHANGES_BUDGET, rid)
        # Where a file changed matters more than which pointers it had, and the newest step more than older ones. A list
        # that has to go becomes "unknown", so that a part of it is never taken for all of it.
        for kind, key in (("current_ptr_ids", "ptr_ids"), ("retired_ptr_ids", "ptr_ids"), ("changed_locators", "locators")):
            for item in (i for step in recent if step[kind] != "unknown" for i in step[kind]):
                if over > 0 and (gain := _wire_bytes(item[key]) - _wire_bytes("unknown")) > 0:
                    item[key], over = "unknown", over - gain

    def clipped(record: Mapping[str, Any]) -> dict[str, Any]:
        long = {k: len(v) - cap for k, v in record.items() if isinstance(v, list) and len(v) > cap and k != "transitions"}
        lost = {k: n for k, n in long.items() if k not in ("changed_locators", "retired_ptr_ids", "current_ptr_ids")}
        return {**record, **{k: record[k][:cap] if k in lost else "unknown" for k in long}, **({"omitted": lost} if lost else {})}

    whole = payload
    while _excess(payload, CHANGES_BUDGET, rid) > 0 and (cap or whole["transitions"]):
        if not cap:
            whole["transitions"] = whole["transitions"][1:]
        cap //= 2
        payload = {**clipped(whole), "transitions": [clipped(s) for s in whole["transitions"]],
                   "transitions_omitted": len(steps) - len(whole["transitions"]),
                   "summary": whole["summary"] and clipped(whole["summary"])}
    _require_current(daemon, bundle)
    return payload


def _endpoints(daemon: Any, bundle: Any, pointers: Sequence[str]) -> tuple[list[Any], set[Any]]:
    """What the pointers name, each checked against its file as it is now, and those of media of which nothing was read. A file is
    read once. Nobody is credited with an opening, and nothing is written."""
    from ._open_guard import project_intervals
    from .media_obs import resolve_endpoint
    from .temporal import is_observed

    refs, unread, files = [], set(), {}
    for pointer in pointers:
        media, p = "mptr:" in pointer, None
        try:
            ref, seen = resolve_endpoint(bundle.media_census, bundle.media_obs, pointer) if media else (
                _unit_ref(bundle, p := _resolve(bundle, pointer)), True)
        except ToolError as exc:
            raise ToolError(**{**exc.payload, "hint": TRACE_HINTS[exc.payload["error"]]}) from None
        except ValueError as exc:
            hint = TRACE_HINTS.get(str(exc).partition(": ")[2])
            raise ToolError(exc.reason, **({"hint": hint} if hint else {})) from None
        if media and (span := video_span(ref.locator)):  # it stands on files of measurements: these too are checked, to the last byte
            rows = daemon.video_rows(bundle.media_obs, bundle.media_census.sources[ref.source_id], *span)
            if rows is None or not is_observed(rows):
                raise ToolError("stale_media_pointer", source_id=ref.source_id, hint=TRACE_HINTS["shard"])
        refs.append(ref)
        unread |= set() if seen else {ref}
        files.setdefault(ref.source_id, []).append((ref, p))
    for sid, named in files.items():
        if atlas.snapshot.is_withheld_path(sid) or _is_secret_path(sid):
            raise ToolError("secret_refused", reason="the file name looks like a credential")
        passages = [p for _, p in named if p is not None]
        raw, digest = (_raw(daemon, bundle, passages[0]), bundle.pin.source_obs[sid]["content_sha256"]) if passages else (None, None)
        for p in passages:
            _, start, end, at, protected, *_ = _passage(daemon, bundle, p, raw)
            if any(project_intervals(protected, [(at + start, at + end)])):
                raise ToolError("secret_refused", source_id=sid, reason="the text contains credential-like text")
        if raws := {ref.raw_sha256 for ref, p in named if p is None}:
            _as_indexed(daemon, sid, *raws, lambda: (None, digest or daemon._digested(sid)))
    return refs, unread


def atlas_trace(daemon: Any, bundle: Any, args: dict[str, Any], session: str, rid: Any = LONGEST_ID) -> dict[str, Any]:
    kind, pointers = args["kind"], sorted(set(args["pointers"]))
    if not (2 if kind == "conflict" else 1) <= len(pointers) <= MAX_EVENT_UNITS:
        raise ToolError("invalid_unit_count", current_cursor=bundle.cursor)
    (refs, unread), opened = _endpoints(daemon, bundle, pointers), daemon.opened(session)
    _require_current(daemon, bundle)
    if kind != "confirmed" and unread - opened:
        raise ToolError("invalid_pointer", hint=TRACE_HINTS["media"])
    if kind == "confirmed" and (unopened := sorted({ref.source_id for ref in refs if endpoint_key(ref) not in opened})):
        raise ToolError("unverified", unopened=unopened, current_cursor=bundle.cursor)
    # A retry is the same event, but not the same confirmation from two sessions. Notes and conflicts are told apart by content.
    once = [kind, pointers, args["summary"], session, *(ref for ref in refs if isinstance(ref, MediaRef))]
    try:
        receipt = daemon.record_trace(bundle.cursor, kind, refs, json.dumps(once), args["summary"], session=session,
                                      generation=bundle.generation)
    except TimeoutError:
        raise ToolError("busy") from None
    except ValueError as exc:
        reason = getattr(exc, "reason", "invalid_trace")
        secret = reason.startswith("secret")
        detail = str(exc).partition(": ")[2] if hasattr(exc, "reason") else ""  # our own refusals never quote the text
        hint = TRACE_HINTS.get(detail) or TRACE_HINTS.get(reason)  # a refusal about a pointer names its hint
        raise ToolError("secret_refused" if secret else reason, current_cursor=daemon.bundle.cursor,
                        **({"hint": hint} if hint else {}), **({"detail": detail} if detail and detail not in TRACE_HINTS and not secret else {})) from None
    if receipt["status"] == "unverified":  # a confirmation of something this session has not opened
        raise ToolError("unverified", unopened=receipt["unopened"], current_cursor=bundle.cursor)
    return receipt


HANDLERS = {"atlas_map": atlas_map, "atlas_open": atlas_open, "atlas_changes": atlas_changes, "atlas_trace": atlas_trace}


def _not_ready(daemon: Any, tool: str, since: str = "") -> dict[str, Any]:
    """The answer to a call of `tool` while there is no index to ask: what is happening, and when to come back."""
    now = daemon.readiness_status()
    failed = now["status"] == "failed"
    return {"error": "index_not_ready", "status": now["status"] if now["status"] in ("failed", "syncing") else "indexing", "ready": False,
            "progress": now["progress"][:200] or now["status"], "encoder_mode": now["encoder_mode"],
            "encoder_reason": now["encoder_reason"][:MAX_REASON_CHARS],
            "hint": "Indexing failed and is tried again; `progress` says why. Read the files directly meanwhile." if failed else
                    HINTS["refresh_incomplete"] if since else "Index is warming in the background; retry "
                    f"{'atlas_changes' if tool == 'atlas_changes' else 'atlas_map'} in a moment."}


class LivingSession:
    def __init__(self, daemon: Any, session: str):
        self.daemon, self.session = daemon, session

    def handle(self, msg: Any) -> dict[str, Any] | None:
        refuse = lambda message: _reply(None, error={"code": -32600, "message": message})
        if not isinstance(msg, dict) or msg.get("jsonrpc") != "2.0" or not isinstance(msg.get("method"), str):
            return refuse("Invalid Request")
        if "id" not in msg:
            return None  # a notification is never answered
        rid, params = msg["id"], msg.get("params") if isinstance(msg.get("params"), dict) else {}
        if type(rid) not in (str, int):
            return refuse("Invalid Request")
        if len(json.dumps(rid)) > MAX_ID_BYTES:  # every reply repeats it, so it is not repeated even here
            return refuse("request id exceeds frame budget")
        try:
            return _reply(rid, result=self.reply(msg["method"], params, rid))
        except RpcError as exc:
            return _reply(rid, error={"code": exc.code, "message": exc.message})

    def reply(self, method: str, params: Mapping[str, Any], rid: Any = LONGEST_ID) -> dict[str, Any]:
        if method == "initialize":
            want = params.get("protocolVersion")
            return {"protocolVersion": want if want in PROTOCOLS else PROTOCOLS[0],
                    "capabilities": {"tools": {"listChanged": False}},
                    "serverInfo": {"name": "atlas", "version": "1.0"}, "instructions": INSTRUCTIONS}
        if method in ("ping", "tools/list"):
            return {"tools": TOOLS} if method == "tools/list" else {}
        if method != "tools/call":
            raise RpcError(-32601, "Method not found")
        name = params.get("name")
        if not isinstance(name, str) or name not in HANDLERS:
            raise RpcError(-32602, "Unknown tool")
        with self.daemon.foreground_request():
            try:
                args = _args(params.get("arguments") or {}, name)
                # Changes since a cursor are told after a check of the folder, which has a time limit of its own and makes the index ready.
                checks = name == "atlas_changes" and bool(args["since"].strip())
                sync_wait = min(FIRST_SYNC_WAIT_S, FIRST_INDEX_WAIT_S * (FIRST_SYNC_WAIT_S / 1.2))
                wait_s = (sync_wait if FIRST_INDEX_WAIT_S > 0 and self.daemon.bundle is None and self.daemon.state != "failed"
                          and getattr(self.daemon, "has_saved_index", lambda: False)() else FIRST_INDEX_WAIT_S)
                if (bundle := None if checks else self.daemon.current_bundle(wait_s)) is None and not checks:
                    error = _not_ready(self.daemon, name)
                else:
                    answer = HANDLERS[name](self.daemon, bundle, args, self.session, rid)
                    if name == "atlas_map" and bool(str(args.get("query") or "").strip()) and args.get("view", "search") == "search":
                        self.daemon._timing_once("first_search")
                    about = answer.about if isinstance(answer, Pictured) else answer
                    if name == "atlas_open" and about.get("verified") is True:
                        self.daemon._timing_once("first_verified_open")
                    if isinstance(answer, Pictured):  # its size was checked with this very id
                        return _result_blocks(answer)
                    # An opened passage is as long as `max_chars` allows. Everything else has a limit, whatever its handler did.
                    if name == "atlas_open" or _excess(answer, CHANGES_BUDGET if name == "atlas_changes" else MAP_BUDGET, rid) <= 0:
                        return _result(answer)
                    error = ToolError("reply_too_large").payload
            except ToolError as exc:
                error = exc.payload
            except Exception as exc:  # the message could quote file content: only its type leaves the daemon
                print(f"{name} failed: {type(exc).__name__}: {exc}", file=sys.stderr)
                error = ToolError("internal_error", reason=type(exc).__name__).payload
            return _result(_cut_to_fit(error, rid), is_error=True)
