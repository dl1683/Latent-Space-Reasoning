"""The living MCP server: four flat tools over one folder, and the stdio proxy an agent starts for them.

`atlas mcp` runs only the proxy half of this file: it finds or starts the folder's background process, proves who
it is talking to, and copies bytes. Importing this module and running the proxy use the standard library alone.
The tool half runs inside the background process (`atlas/daemon.py`) and imports the engine when first called.

Every answer is computed from one published bundle, so it describes exactly one generation of the index.
"""
from __future__ import annotations

import argparse, functools, hashlib, json, os, re, socket, subprocess, sys, time
from collections import Counter
from pathlib import Path
from typing import Any, Iterator, Mapping, NamedTuple, Sequence

import atlas  # its submodules load on first use: the proxy never touches them
from .mcp_orient import AUTH_TIMEOUT_S, PROTOCOLS, RpcError, _encode_frame, _read_line, pump_stdio
from .traces import UnitRef, make_ptr_id

READY_TIMEOUT_S, PDF_WAIT_S = 15.0, 30.0
FIRST_INDEX_WAIT_S = 1.2  # a call is answered within 1.5 s: the rest is for waking up and writing the reply
LOCK_HELD_EXIT = 3  # exit code of a daemon that found another one already serving the folder
MAX_TEXT_BYTES = 2_000_000  # the corpus scanner's own limit for a text file
MAP_BUDGET, CHANGES_BUDGET, MAX_QUERY_CHARS = 3500, 16000, 2000  # bytes of one whole reply line; query characters
MAX_ID_BYTES = 128  # of a request id as it is written into the reply
LONGEST_ID = "0" * (MAX_ID_BYTES - 2)  # what a reply is measured with when its request id is not known
MAX_RELATIONS, MAX_LEADS = 3, 2  # witnessed and unverified relationships shown with one file
MAX_TERM_CHARS, MAX_REASON_CHARS = 40, 120  # per word of a cue; of the encoder's reason
MAX_TRIED, HEADER_ROOM, LEAST_RECORD = 256, 1500, 100  # records of one list tried for room; bytes the header leaves; of a record
MAX_REDLINES = 16  # tracked changes shown with one opened paragraph
MODALITIES = ("all", "text", "code", "pdf", "image", "audio", "video")
_SUFFIXES = {
    "pdf": "pdf",
    "image": "png jpg jpeg gif webp bmp tif tiff svg heic",
    "audio": "mp3 wav m4a flac ogg opus aac",
    "video": "mp4 mov mkv webm avi m4v",
    "code": "py pyi ipynb js jsx mjs cjs ts tsx java kt kts scala go rs rb php c h cc cpp cxx hpp cs swift m mm r jl lua pl sh "
            "bash zsh ps1 bat cmd sql html css scss less vue svelte json jsonc yaml yml toml ini cfg xml gradle tf proto "
            "graphql cmake dockerfile makefile"
}
_MODALITY = {suffix: kind for kind, names in _SUFFIXES.items() for suffix in names.split()}
_LANDMARK = re.compile(r"(?i)(readme|overview|architecture|design|index|main|summary|pyproject|package|contributing)\b")
_secret_ranges = functools.lru_cache(8)(lambda raw: atlas.chunk.redact_source_bytes_v3(raw)[1])  # about 1 s for 600 KB
_PTR = re.compile(r"p_[0-9a-f]{12}_(0|[1-9][0-9]{0,15})")


def modality_of(source_id: str) -> str:
    return _MODALITY.get(re.split(r"[/.]", source_id.lower())[-1], "text")


# ---------------------------------------------------------------------- client side: standard library only
Place = NamedTuple("Place", [("root", Path), ("index", Path)])


def parse_place(prog: str, argv: Sequence[str], *, options: bool = False) -> tuple[Place, argparse.Namespace]:
    parser = argparse.ArgumentParser(prog=f"atlas {prog}")
    parser.add_argument("dir", nargs="?", default=".", help="folder to index (default: the current one)")
    parser.add_argument("--dir", dest="dir_option", metavar="DIR", help=argparse.SUPPRESS)
    parser.add_argument("--index", metavar="PATH", help="where the index is kept (default: DIR/.atlas)")
    if options:
        parser.add_argument("--containers", action=argparse.BooleanOptionalAction, default=None,
                            help="index PDF and Word files (default: yes for a new index)")
        parser.add_argument("--encoder", choices=("hash", "onnx"), help="default: hash, which needs no model file")
        parser.add_argument("--onnx-model", metavar="PATH", type=os.path.abspath, help="local BGE ONNX model, for search by meaning")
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
        if args.onnx_model and args.encoder is None:
            args.encoder = "onnx"  # naming the model is asking for it
        if (args.encoder == "onnx") != bool(args.onnx_model):
            parser.error("--encoder onnx and --onnx-model PATH go together")
        if not args.poll_s > 0 or args.reconcile_every < 1:
            parser.error("--poll-s and --reconcile-every must be positive")
    return Place(root, index), args


def read_descriptor(index: Path) -> dict[str, Any] | None:
    try:
        doc = json.loads((index / "daemon.json").read_bytes())
        return doc if isinstance(doc, dict) and doc.get("schema") == "atlas.daemon.v1" else None
    except (OSError, ValueError):
        return None


def connect_daemon(place: Place, op: str = "mcp") -> tuple[socket.socket, dict[str, Any]] | None:
    """An authenticated connection for `op` (`mcp`, `status` or `stop`) and the daemon's hello, else None.

    The process id is never consulted. The token shows the daemon who we are. The instance id it must send back is
    known only from the owner-readable descriptor, so another program on a reused port cannot pass for it."""
    doc, sock = read_descriptor(place.index), None
    try:
        sock = socket.create_connection(("127.0.0.1", int(doc["port"])), timeout=AUTH_TIMEOUT_S)
        sock.sendall(json.dumps({"auth": doc["bearer_token"], "op": op}).encode() + b"\n")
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
    return {name: os.path.abspath(path) for name in MODEL_PATHS if (path := os.environ.get(name))}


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
    place, _ = parse_place("mcp", argv)
    try:
        sock, _ = ensure_daemon(place)
    except OSError as exc:
        print(f"atlas mcp: {exc}", file=sys.stderr)
        return 1
    with os.fdopen(wire, "wb") as out:
        return pump_stdio(sock, out)


# ---------------------------------------------------------------------- tools: run inside the daemon
HINTS = {  # what to do next, where that is not to correct the arguments and the error does not say so itself
    "stale_source": "the file changed after it was indexed; retry atlas_map in a few seconds",
    "secret_refused": "this is withheld on purpose; do not retry",
    "source_unavailable": "the file cannot be read right now; retry shortly or use another pointer",
    "verification_failed": "do not cite this pointer; call atlas_map again",
    "internal_error": "retry once; if it fails again, read the files directly",
    "stale_generation": "call atlas_map again",
    "invalid_unit_count": "pass 1 to 20 different ptr_ids in `pointers`, and at least 2 for kind=\"conflict\"",
    "invalid_summary": "kind=\"note\" needs a `summary` of up to 300 characters",
    "unverified": "nothing was recorded: open each of `unopened` with atlas_open in this session, then send the same call again",
    "busy": "the index is being updated and nothing was recorded; retry shortly",
    "reply_too_large": "ask for less: a smaller k, or fewer paths",
    "text_too_long": "shorten `summary` to at most 300 characters",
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
TOOLS = [
    _tool("atlas_map", "START HERE, before grep or glob: finds the files and passages (ptr_id) that match a query, gives an "
          "overview without one, and with view=\"conflicts\" lists supersessions, contradictions and tracked changes. Previews "
          "are cut short, so call atlas_open(ptr_id=...) before you cite or answer.",
          query={**_STR, "default": "", "description": "What to look for. Empty: overview. In other views: what to list first."},
          modality={**_STR, "enum": list(MODALITIES), "default": "all",
                    "description": "Only files of this kind. Images (except SVG), audio and video are not read yet, only counted in "
                                   "coverage_gaps.media_not_indexed."},
          k={"type": "integer", "default": 8, "description": "Number of results, 1 to 20."},
          view={**_STR, "enum": ["search", "conflicts", "notes"], "default": "search",
                "description": "conflicts: `verified` is witnessed in the files, `candidates` are unverified leads, `conflicts` "
                               "were reported by agents. notes: what agents recorded."},
          include_bridges={"type": "boolean", "default": False,
                           "description": "Also return related passages that may not match the query words."}),
    _tool("atlas_open", "Returns the exact text behind one ptr_id, verified against the file as it is now, with any tracked "
          "changes of a Word paragraph. Call it before you cite or rely on anything atlas_map showed; page and paragraph "
          "numbers count from 0.",
          ["ptr_id"], ptr_id={**_STR, "description": "A ptr_id from atlas_map."},
          max_chars={"type": "integer", "default": 4000, "description": "1 to 16000."}),
    _tool("atlas_changes", "Lists the files added, modified and removed since the gen_cursor of an earlier reply, where each "
          "changed, and the ptr_ids that replace retired ones. \"unknown\" and `history_unavailable` mean not known, never "
          "unchanged: check those files yourself.",
          since={**_STR, "default": "", "description": "The `gen_cursor` of an earlier reply (it contains colons), not a ptr_id "
                                                       "(p_...). Empty: all kept history."},
          paths={"type": "array", "items": _STR, "default": [], "description": "Only these files or folders."}),
    _tool("atlas_trace", "Records what you learned about pointers for later sessions: confirmed (useful together), dead_end, "
          "note, or conflict (they seem to disagree; stored as a candidate). Open the pointers with atlas_open first.",
          ["kind", "pointers"], kind={**_STR, "enum": ["confirmed", "dead_end", "note", "conflict"]},
          pointers={"type": "array", "items": _STR, "description": "Current ptr_ids: 1 to 20, for a conflict 2 to 20."},
          summary={**_STR, "default": "", "description": "Up to 300 characters. Required for a note."}),
]
INSTRUCTIONS = (
    "Atlas keeps a current index of this folder. 1. atlas_map(query=...) finds where something is; "
    "atlas_map(view=\"conflicts\", query=...) lists contradictions, supersessions and tracked changes. "
    "2. atlas_open(ptr_id=...) returns the verified exact text: always do this before you cite or answer. "
    "3. atlas_changes(since=gen_cursor) shows what changed since an earlier reply. "
    "4. atlas_trace leaves findings for later sessions. An error or an `indexing` reply says in `hint` what to do next.")


def _result(payload: Mapping[str, Any], *, is_error: bool = False) -> dict[str, Any]:
    text = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    return {"content": [{"type": "text", "text": text}], "isError": is_error}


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
            raise ToolError("invalid_arguments", argument=key, expected=spec.get("enum", spec["type"]))
        out[key] = value
    return out


def _resolve(bundle: Any, pointer: str) -> Any:
    """The snapshot record behind an active ptr_id. Its number is the unit id, so an id stays valid for exactly as
    long as its generation is the current one, also across a restart of the daemon."""
    match = _PTR.fullmatch(pointer)
    if match is None:
        raise ToolError("invalid_pointer", hint="pass a ptr_id returned by atlas_map")
    uid = int(match[1])
    if pointer != make_ptr_id(bundle.cursor, uid):
        raise ToolError("stale_generation", current_cursor=bundle.cursor, hint="call atlas_map again")
    if uid not in bundle.pin.active_set:
        raise ToolError("invalid_pointer", hint="no such pointer in this generation")
    return bundle.pin.pointers[uid]


def _require_current(daemon: Any, bundle: Any) -> None:
    """The last step before an answer is released: refuse it if a newer generation was published meanwhile, or if the
    index was replaced by another process and has still to be checked against the folder (no cursor is current then)."""
    now = daemon.current_bundle(0)
    if now is None or now.cursor != bundle.cursor:
        raise ToolError("stale_generation", current_cursor=now and now.cursor, hint="call atlas_map again")


def _where(p: Any) -> str:
    return p.source_id + (f"#{p.locator}" if atlas.snapshot.is_derived_pointer(p) else
                          f":L{p.line_start}-L{p.line_end}" if p.line_start else f":bytes={p.byte_start}-{p.byte_end}")


def _entry(bundle: Any, p: Any, **more: Any) -> dict[str, Any]:
    return {"ptr_id": make_ptr_id(bundle.cursor, p.unit_id), "locator": _where(p), **more}


def _preview(bundle: Any, p: Any) -> dict[str, str]:
    text = bundle.previews.get(int(p.unit_id))  # made while indexing: a map never reads a file
    return {"preview": text} if text else {}


# What each kind of relationship is called for the source at either end of it; None: not worth telling there.
_RELATIONS = {"explicit_supersession": ("supersedes", "superseded_by"), "ast_deprecation_witness": ("deprecated_call", None),
              "ooxml_track_changes": ("track_changes", None), "explicit_reference": ("references", None),
              "nli_contradiction": ("possible_contradiction", "possible_contradiction"),
              "ast_signature_mismatch": ("possible_signature_mismatch", None)}
_RANK = {kind: n for n, kind in enumerate(_RELATIONS)}
_NOT_A_CONFLICT = ("explicit_reference", "nli_entailment")


def _edges(bundle: Any, channel: str, source_ids: Sequence[str] | None = None, query: str = "") -> list[dict[str, Any]]:
    """Relationships of one channel, only those whose files at both ends are indexed exactly as they were read. Those that
    match `query` come first."""
    if bundle.tensions is None:
        return []
    active = {s: e["content_sha256"] for s, e in bundle.pin.source_obs.items() if e.get("content_sha256")}
    return bundle.tensions.query_edges(source_ids, query or None, active, channel)


def _part(end: Mapping[str, Any], detail: Mapping[str, Any]) -> str:
    """The page or paragraph an end is in, if it is in a document."""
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


def _redline(e: Mapping[str, Any]) -> dict[str, Any]:
    """One tracked change exactly as Word recorded it. Neighbours are never joined, whoever made them: `part_idx` counts
    the changes of the document in order, and only the reader can tell whether one replaced the other."""
    d = e["detail"]
    return {"locator": f"{e['src']['source_id']}#{_part(e['src'], d)}", **{k: d[k] for k in ("author", "date") if d[k]},
            "part_idx": d["part_idx"], {"del": "deleted", "ins": "inserted"}[d["op"]]: d["text"] or "[withheld]"}


def _relations(bundle: Any, source_ids: Sequence[str], query: str) -> dict[str, dict[str, Any]]:
    """The relationships of each source that has some, told from its side: what the files witness, the most telling kinds
    first, then unverified leads, which say so in `channel` and are to be checked with `atlas_open`."""
    out: dict[str, dict[str, Any]] = {}
    for channel, label, most, rest in (("VERIFIED", "VERIFIED", MAX_RELATIONS, "more_relations"),
                                       ("CANDIDATE", "candidate", MAX_LEADS, "more_candidates")):
        found: dict[str, list[tuple]] = {s: [] for s in source_ids}
        for e in _edges(bundle, channel, source_ids, query):
            for (here, there), name in zip((("src", "dst"), ("dst", "src")), _RELATIONS.get(e["kind"], ())):
                if name and (sid := e[here]["source_id"]) in found:
                    found[sid].append((_RANK[e["kind"]], name, e, there))
        for sid, rows in found.items():
            rows.sort(key=lambda row: row[0])
            for _, name, e, there in rows[:most]:
                d, item = e["detail"], {"kind": name, "channel": label, **_end(bundle, e[there], e["detail"])}
                if e["kind"] == "ooxml_track_changes":
                    item |= _redline(e)
                elif channel == "CANDIDATE":
                    item |= {k: d[k] for k in ("symbol", "reason") if d.get(k)}
                    item |= {"score": round(d["nli_contra"], 2)} if "nli_contra" in d else {}
                elif name == "deprecated_call":
                    item["symbol"] = d["symbol"]
                elif quote := next((e[side]["quote"] for side in ("src", "dst") if e[side]["source_id"] == d.get("cited_by")), ""):
                    item["witness"] = quote
                out.setdefault(sid, {}).setdefault("relations", []).append(item)
            if len(rows) > most:
                out[sid][rest] = len(rows) - most
    return out


def _disputes(bundle: Any, channel: str, args: Mapping[str, Any]) -> list[dict[str, Any]]:
    """The relationships of one channel that are conflicts and touch a file of the kind asked for, in the order to show them."""
    edges = [e for e in _edges(bundle, channel, None, args["query"]) if e["kind"] not in _NOT_A_CONFLICT and (
        args["modality"] == "all" or args["modality"] in (modality_of(e[side]["source_id"]) for side in ("src", "dst")))]
    return edges if args["query"].strip() else sorted(edges, key=lambda e: _RANK[e["kind"]])


def _dispute(bundle: Any, e: Mapping[str, Any]) -> dict[str, Any]:
    """A whole conflict, with both of its sides."""
    d, item = e["detail"], {"id": e["id"], "kind": _RELATIONS[e["kind"]][0], "channel": e["channel"]}
    if e["channel"] == "CANDIDATE":
        item["label"] = "unverified lead; verify via atlas_open"
    if e["kind"] == "ooxml_track_changes":
        return {**item, **_end(bundle, e["src"], d), **_redline(e)}
    for side in ("src", "dst"):
        item[side] = {**_end(bundle, e[side], d), **({"quote": e[side]["quote"]} if e[side]["quote"] else {})}
    item |= {k: d[k] for k in ("symbol", "reason") if d.get(k)}
    return item | ({"score": round(d["nli_contra"], 2)} if "nli_contra" in d else {})


def _search(bundle: Any, args: Mapping[str, Any], mask: Any) -> dict[str, Any]:
    k, bridged = args["k"], args["include_bridges"] and bundle.bridge_backend is not None
    pin, backend = bundle.pin, bundle.bridge_backend if bridged else bundle.backend
    found, _ = backend.orient(args["query"], k=k if args["modality"] == "all" else min(160, 8 * k), hop2_quota=0, max_per_source=2)
    kept = lambda p: bool(mask[int(pin.id_to_pos[p.unit_id])])
    bm25 = (reader := bundle.backend.atlas)._bm25_for(pin)
    ids, groups = [p.unit_id for p in found.pointers], {}
    matched, about = dict(zip(ids, found.pointer_matched_terms)), dict(zip(ids, found.pointer_terms))
    pointers = [p for p in found.pointers if kept(p)][:k]
    if len(pointers) < k and args["modality"] != "all":  # the filter left room: add the best word matches it allows
        have = {p.unit_id for p in pointers}
        more = bm25.top_with_scores(args["query"], 2 * k, distinct=True, safe_mask=mask)[0]
        pointers += [pin.pointers[u] for u in more if u not in have][:k - len(pointers)]
    short = lambda terms: [t[:MAX_TERM_CHARS] for t in terms]
    for p in pointers:
        words, shown = list(matched.get(p.unit_id, ())), _preview(bundle, p)
        cues = {"matches": words[:6]}
        if not shown:  # the preview says better what the passage is about
            terms = about.get(p.unit_id) or reader._signature_terms(pin, bm25, p.unit_id, 4)
            cues["about"] = [t for t in terms if t not in words][:4]
        cue = "; ".join(f"{label}: {', '.join(short(terms))}" for label, terms in cues.items() if terms)
        group = groups.setdefault(p.source_id, {"source_id": p.source_id, "scope": bundle.scopes.get(p.source_id, ""),
                                                "modality": modality_of(p.source_id), "changed": p.source_id in bundle.changed,
                                                "spans": []})
        group["spans"].append(_entry(bundle, p, **shown, **({"cue": cue} if cue else {})))
    for sid, relations in _relations(bundle, list(groups), args["query"]).items():
        groups[sid].update(relations)
    lost = {"terms_found_nowhere": short(found.zero_hit_terms)[:6]} if found.zero_hit_terms else {}
    out: dict[str, Any] = {"hits": list(groups.values()), **lost}
    out["hint"] = "Previews are cut short; verify with atlas_open(ptr_id=...) before citing." if groups else (
        "Nothing matched. Try other words, or call atlas_map without a query for an overview.")
    if bridged:
        out["bridges"] = [_entry(bundle, p, **_preview(bundle, p), near=[_entry(bundle, pin.pointers[u])["ptr_id"] for u in via])
                          for p, via in zip(found.bridge_pointers, found.bridge_via) if kept(p)]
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
                          for i in sorted(counts, key=rank)[:args["k"]]],
            "active_conflicts": len(_disputes(bundle, "VERIFIED", args)) + len(_recorded(bundle, {**args, "view": "conflicts"})),
            "candidate_conflicts": len(_disputes(bundle, "CANDIDATE", args)),  # unverified leads
            "active_notes": len(_recorded(bundle, {**args, "view": "notes"})),
            "hint": "Search with atlas_map(query=...), or list what disagrees with atlas_map(view=\"conflicts\")."}


def _recorded(bundle: Any, args: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Notes or conflicts that agents recorded: those that share the most words with the query first, then the newest."""
    words = lambda *texts: set(re.findall(r"[^\W_]+", " ".join(texts).lower()))
    records = bundle.traces.agent_notes if args["view"] == "notes" else bundle.traces.conflict_trails
    wanted = words(args["query"])
    return [{"id": r["id"], "label": r.get("label", r.get("channel")), "summary": r["summary"], "recorded_utc": r["wall_utc"],
             "pointers": [_entry(bundle, bundle.pin.pointers[u[1]]) for u in r["units"]]}
            for r in sorted(records[::-1], key=lambda r: -len(wanted & words(r["summary"], *(u[0] for u in r["units"]))))
            if args["modality"] == "all" or any(modality_of(u[0]) == args["modality"] for u in r["units"])]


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


def _shed(payload: dict[str, Any]) -> Iterator[None]:
    """Remove one thing from the reply to a search, an overview or a list of notes at a time, the least useful first."""
    hits, bridges = payload.get("hits", []), payload.get("bridges", [])
    spans = [span for hit in hits for span in hit["spans"]]

    def drop(name: str, keep: int) -> Iterator[None]:
        while len(items := payload.get(name, ())) > keep:
            part = {"hits": "spans", "notes": "pointers"}.get(name)  # the only entries that may lose a part
            (items[-1][part] if part and len(items[-1][part]) > 1 else items).pop()
            yield

    def strip(items: Sequence[dict[str, Any]], *names: str) -> Iterator[None]:
        for name in names:
            for item in items[::-1]:
                if item.pop(name, None):
                    yield

    for hit in hits[::-1]:  # leads before anything that is verified
        while (relations := hit.get("relations")) and relations[-1]["channel"] == "candidate":
            relations.pop()
            hit["more_candidates"] = hit.get("more_candidates", 0) + 1
            if not relations:
                del hit["relations"]
            yield
    yield from drop("bridges", 3)
    for hit in hits[::-1]:
        if len(relations := hit.get("relations", ())) > 1:
            hit["more_relations"] = hit.get("more_relations", 0) + len(relations) - 1
            del relations[1:]
            yield
    yield from strip(bridges, "preview")
    yield from strip(spans[3:], "preview")  # a pointer without a preview is still worth more than no pointer
    for name, keep in (("top_dirs", 0), ("landmarks", 0), ("hits", 1), ("bridges", 0)):
        yield from drop(name, keep)
    yield from strip(hits, "relations", "scope")
    yield from strip(spans[:1], "preview", "cue")
    yield from strip([payload], "terms_found_nowhere")
    for name in ("hits", "notes"):
        yield from drop(name, 0)
    yield from strip([payload], "encoder_reason", "coverage_gaps", "watch_state")


def atlas_map(daemon: Any, bundle: Any, args: dict[str, Any], session: str, rid: Any = LONGEST_ID) -> dict[str, Any]:
    import numpy as np

    args["k"] = max(1, min(20, args["k"]))
    if len(args["query"]) > MAX_QUERY_CHARS:
        raise ToolError("invalid_arguments", argument="query", expected=f"at most {MAX_QUERY_CHARS} characters")
    pin, view = bundle.pin, args["view"]
    header = {"gen_cursor": bundle.cursor, "watch_state": daemon.watch_state(), "encoder_mode": bundle.encoder_mode,
              "encoder_reason": bundle.encoder_reason[:MAX_REASON_CHARS], "modality_counts": bundle.modalities,
              "coverage_gaps": bundle.coverage}
    if view == "conflicts":  # what the files themselves witness first, then what agents reported, then guesses
        payload = {**header, "hint": "Open both sides with atlas_open(ptr_id=...) before you report a conflict."}
        if bundle.tensions is not None and bundle.tensions.needs_reconcile:
            payload["scan_pending"] = True  # not every file has been searched for relationships yet
        show = functools.partial(_dispute, bundle)
        _pack(payload, {"verified": (_disputes(bundle, "VERIFIED", args), show), "conflicts": (_recorded(bundle, args), dict),
                        "candidates": (_disputes(bundle, "CANDIDATE", args), show)}, args["k"], rid)
        _require_current(daemon, bundle)
        return payload
    if view == "search":
        mask = pin._pos_safe_mask
        if args["modality"] != "all":
            mask = mask & np.array([modality_of(s) == args["modality"] for s in pin._src_names] or [False])[pin._pos_src_idx]
        body = (_search if args["query"].strip() else _landscape)(bundle, args, mask)
        unread = bundle.coverage.get("media_not_indexed", {}).get(args["modality"], 0) - bundle.modalities.get(args["modality"], 0)
        if unread > 0 and not (body.get("hits") or body.get("landmarks")):
            body["hint"] = (f"media_not_indexed: this folder has {unread} {args['modality']} file(s) that Atlas has not read, so "
                            "an empty answer does not mean there are none. List and inspect them directly.")
    else:
        notes = _recorded(bundle, args)
        body = {"totals": {"notes": len(notes)}, "notes": notes[:args["k"]],
                "hint": "Notes are what agents wrote, not evidence; open their pointers with atlas_open(ptr_id=...)."}
    payload = {**header, **body}
    if _excess(payload, MAP_BUDGET, rid) > 0:
        payload["truncated"] = True
        for _ in _shed(payload):
            if _excess(payload, MAP_BUDGET, rid) <= 0:
                break
    _require_current(daemon, bundle)
    return payload


def atlas_open(daemon: Any, bundle: Any, args: dict[str, Any], session: str, rid: Any = LONGEST_ID) -> dict[str, Any]:
    p, limit = _resolve(bundle, args["ptr_id"]), max(1, min(16000, args["max_chars"]))
    if atlas.snapshot.is_withheld_path(p.source_id):
        raise ToolError("secret_refused", reason="the file name looks like a credential")
    derived, sid = atlas.snapshot.is_derived_pointer(p), p.source_id

    def stale(reason: str) -> ToolError:
        daemon.suspect(sid)
        return ToolError("stale_source", source_id=sid, reason=reason)

    try:
        if atlas.chunk.is_excluded_relpath(daemon.root, sid):
            raise stale("excluded")
        raw = atlas.chunk._read_scanned_file(
            daemon.root / sid, daemon.root, (daemon.index,), MAX_TEXT_BYTES, container=derived)
    except FileNotFoundError:
        raise stale("missing") from None
    except OSError as exc:  # locked, replaced by a link, or its .gitignore cannot be read: nothing was read
        raise ToolError("source_unavailable", source_id=sid, reason=type(exc).__name__) from None
    except ValueError:  # a control or non-printing character in the file name
        raise ToolError("source_unavailable", source_id=sid, reason="unsupported_file_name") from None
    file_sha256 = (bundle.pin.source_obs.get(sid) or {}).get("content_sha256")
    if not isinstance(raw, bytes) or hashlib.sha256(raw).hexdigest() != file_sha256:
        raise stale("changed")
    if derived:
        job = daemon.pdf.submit(daemon.derived_span, raw, p)
        try:
            span, start, protected = job.result(PDF_WAIT_S)
        except TimeoutError:
            job.cancel()
            raise ToolError("busy", hint="the index is being updated; retry shortly") from None
        except Exception as exc:  # any failure to reproduce the span refuses it
            raise ToolError("verification_failed", source_id=sid, reason=getattr(exc, "reason", type(exc).__name__)) from None
    else:
        span, start, protected = raw[p.byte_start:p.byte_end], p.byte_start, _secret_ranges(raw)
        if hashlib.sha256(span).hexdigest() != p.sha256:
            raise ToolError("verification_failed", source_id=sid, reason="span_sha256_mismatch")
    if any(a < start + len(span) and b > start for a, b in protected):
        raise ToolError("secret_refused", source_id=sid, reason="the passage contains credential-like text")
    try:
        text = span.decode("utf-8")
    except UnicodeDecodeError:  # a decoded copy would not be the file's exact text
        raise ToolError("non_utf8_span", source_id=sid, locator=_where(p), hint="read the file directly") from None
    changes = [e for e in _edges(bundle, "VERIFIED", (sid,)) if e["kind"] == "ooxml_track_changes"
               and _part(e["src"], e["detail"]) == p.locator] if derived else []
    redlines = [{k: v for k, v in _redline(e).items() if k != "locator"}
                for e in sorted(changes, key=lambda e: e["detail"]["part_idx"])]
    _require_current(daemon, bundle)
    daemon.buffer_coaccess(bundle.generation, sid, session)  # only what was opened and verified counts as used
    return {"gen_cursor": bundle.cursor, "ptr_id": args["ptr_id"], "source_id": sid, "locator": _where(p),
            "file_sha256": file_sha256, "span_sha256": hashlib.sha256(span).hexdigest(), "verified": True,
            "text": text[:limit], **({"truncated": True, "total_chars": len(text)} if len(text) > limit else {}),
            **({"track_changes": redlines[:MAX_REDLINES]} if redlines else {}),
            **({"more_track_changes": n} if (n := len(redlines) - MAX_REDLINES) > 0 else {})}


def atlas_changes(daemon: Any, bundle: Any, args: dict[str, Any], session: str, rid: Any = LONGEST_ID) -> dict[str, Any]:
    since = args["since"].strip()
    if _PTR.fullmatch(since):
        raise ToolError("invalid_arguments", argument="since",
                        hint="that is a ptr_id; pass the `gen_cursor` of an earlier atlas_map reply, or \"\" for all kept history")
    payload = bundle.journal.query_since(since, args["paths"])
    steps, cap = payload["transitions"], 64
    for kind in ("affected_notes", "affected_conflicts"):
        payload[kind] = list(dict.fromkeys(i for step in steps for i in step.get(kind, ())))
    payload["watch_state"] = daemon.watch_state()
    payload["hint"] = "Next time pass to_cursor as `since`. Pointers from before it are retired: get new ones from atlas_map." if (
        payload["history_status"] == "ok") else "Changes before to_cursor were not all seen: compare the files yourself."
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


def atlas_trace(daemon: Any, bundle: Any, args: dict[str, Any], session: str, rid: Any = LONGEST_ID) -> dict[str, Any]:
    refs = []
    for p in (_resolve(bundle, pointer) for pointer in args["pointers"]):
        entry = bundle.pin.source_obs[p.source_id]
        refs.append(UnitRef(p.source_id, int(p.unit_id), entry["occurrence_id"], atlas.snapshot.pointer_content_sha256(p),
                            entry["content_sha256"], entry.get("extractor_spec_sha256", "")))
    # A retry is the same event. So is the same note from two sessions, but not the same confirmation.
    once = [args["kind"], sorted(set(args["pointers"])), args["summary"], session if args["kind"] in (
        "confirmed", "dead_end") else ""]
    try:
        receipt = daemon.record_trace(bundle.cursor, args["kind"], refs, json.dumps(once), args["summary"], session=session)
    except TimeoutError:
        raise ToolError("busy") from None
    except ValueError as exc:
        reason = getattr(exc, "reason", "invalid_trace")
        secret = reason.startswith("secret")
        detail = str(exc).partition(": ")[2] if hasattr(exc, "reason") else ""  # our own refusals never quote the text
        raise ToolError("secret_refused" if secret else reason, current_cursor=daemon.bundle.cursor,
                        **({"detail": detail} if detail and not secret else {})) from None
    if receipt["status"] == "unverified":  # a confirmation of something this session has not opened
        raise ToolError("unverified", unopened=receipt["unopened"], current_cursor=bundle.cursor)
    return receipt


HANDLERS = {"atlas_map": atlas_map, "atlas_open": atlas_open, "atlas_changes": atlas_changes, "atlas_trace": atlas_trace}


def _not_ready(daemon: Any) -> dict[str, Any]:
    """The answer while there is no index to ask: what is happening, and when to come back."""
    now = daemon.readiness_status()
    failed = now["status"] == "failed"
    return {"error": "index_not_ready", "status": "failed" if failed else "indexing", "ready": False,
            "progress": now["progress"][:200] or now["status"], "encoder_mode": now["encoder_mode"],
            "encoder_reason": now["encoder_reason"][:MAX_REASON_CHARS],
            "hint": "Indexing failed and is tried again; `progress` says why. Read the files directly meanwhile." if failed else
                    "Index is warming in the background; retry atlas_map in a moment."}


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
        try:
            args = _args(params.get("arguments") or {}, name)
            if (bundle := self.daemon.current_bundle(FIRST_INDEX_WAIT_S)) is None:
                error = _not_ready(self.daemon)
            else:
                answer = HANDLERS[name](self.daemon, bundle, args, self.session, rid)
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
