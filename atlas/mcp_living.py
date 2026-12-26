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
from typing import Any, Mapping, NamedTuple, Sequence

import atlas  # its submodules load on first use: the proxy never touches them
from .mcp_orient import AUTH_TIMEOUT_S, PROTOCOLS, RpcError, _encode_frame, _read_line, pump_stdio
from .traces import UnitRef, make_ptr_id

READY_TIMEOUT_S, FIRST_INDEX_WAIT_S, PDF_WAIT_S = 15.0, 10.0, 30.0
LOCK_HELD_EXIT = 3  # exit code of a daemon that found another one already serving the folder
MAX_TEXT_BYTES = 2_000_000  # the corpus scanner's own limit for a text file
MAP_BUDGET, CHANGES_BUDGET, MAX_QUERY_CHARS = 3500, 16000, 2000  # bytes of one whole reply frame; query characters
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


def _spawn(place: Place, options: Sequence[str]) -> subprocess.Popen:
    """Start the background process with no console, no inherited handles and no shell."""
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": "-1"}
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
class ToolError(Exception):
    def __init__(self, error: str, **more: Any):
        super().__init__(error)
        self.payload = {"error": error, **more}


def _tool(name: str, description: str, required: Sequence[str] = (), **properties: Any) -> dict[str, Any]:
    writes = name == "atlas_trace"
    return {"name": name, "description": description,
            "inputSchema": {"type": "object", "properties": properties, "required": list(required)},
            "annotations": {"readOnlyHint": not writes, "destructiveHint": False, "idempotentHint": True,
                            "openWorldHint": False}}


_STR = {"type": "string"}
TOOLS = [
    _tool("atlas_map", "Search this folder's index, or call with no query for an overview: folders, landmark files and "
          "coverage gaps. Returns pointers (ptr_id) with file locations, never file text. `view` can also list agent "
          "notes or candidate conflicts. PDF page and paragraph numbers in locators count from 0.",
          query={**_STR, "default": "", "description": "What to look for. Empty: overview."},
          modality={**_STR, "enum": list(MODALITIES), "default": "all"},
          k={"type": "integer", "default": 8, "description": "Number of results, 1 to 20."},
          view={**_STR, "enum": ["search", "conflicts", "notes"], "default": "search"},
          include_bridges={"type": "boolean", "default": False,
                           "description": "Also return related passages that may not match the query words."}),
    _tool("atlas_open", "Return the exact text behind one ptr_id after checking that the file still matches the index. "
          "`stale_generation`: call atlas_map again. `stale_source`: the file just changed, retry shortly.",
          ["pointer"], pointer={**_STR, "description": "A ptr_id from atlas_map."},
          max_chars={"type": "integer", "default": 4000, "description": "1 to 16000."}),
    _tool("atlas_changes", "List files added, modified and removed since a gen_cursor from an earlier reply, with changed "
          "line ranges when they are known exactly, and the ids of notes and conflicts those changes retired. "
          "`history_unavailable`: changes before `to_cursor` were not all seen, so compare the files yourself.",
          since={**_STR, "default": "", "description": "A gen_cursor. Empty: all kept history."},
          paths={"type": "array", "items": _STR, "default": [], "description": "Only these files or folders."}),
    _tool("atlas_trace", "Record what you learned about pointers for later sessions: confirmed (useful together), "
          "dead_end, note, or conflict (two or more pointers that seem to disagree; stored as a candidate).",
          ["kind", "pointers"], kind={**_STR, "enum": ["confirmed", "dead_end", "note", "conflict"]},
          pointers={"type": "array", "items": _STR, "description": "Current ptr_ids, up to 20."},
          summary={**_STR, "default": "", "description": "Up to 300 characters. Required for a note."}),
]
INSTRUCTIONS = ("Atlas keeps a current index of this folder. Use atlas_map to find where something is, atlas_open or your "
                "own file tools to read it, atlas_changes to see what changed, and atlas_trace to leave findings.")


def _result(payload: Mapping[str, Any], *, is_error: bool = False) -> dict[str, Any]:
    text = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    return {"content": [{"type": "text", "text": text}], "isError": is_error}


def _fits(payload: Mapping[str, Any], budget: int) -> bool:
    return len(_encode_frame({"jsonrpc": "2.0", "id": "0" * 40, "result": _result(payload)})) < budget


def _args(args: Any, name: str) -> dict[str, Any]:
    """Arguments of one tool with defaults filled in; whole-number floats and a lone string for a list are accepted."""
    schema, out = next(t["inputSchema"] for t in TOOLS if t["name"] == name), {}
    args = {k: v for k, v in args.items() if v is not None} if isinstance(args, dict) else {"": None}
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


def _search(bundle: Any, args: Mapping[str, Any], mask: Any) -> dict[str, Any]:
    k, bridged = args["k"], args["include_bridges"] and bundle.bridge_backend is not None
    pin, backend = bundle.pin, bundle.bridge_backend if bridged else bundle.backend
    found, _ = backend.orient(args["query"], k=k if args["modality"] == "all" else min(160, 8 * k), hop2_quota=0, max_per_source=2)
    kept = lambda p: bool(mask[int(pin.id_to_pos[p.unit_id])])
    pointers = [p for p in found.pointers if kept(p)][:k]
    bm25 = (reader := bundle.backend.atlas)._bm25_for(pin)
    if len(pointers) < k and args["modality"] != "all":  # the filter left room: add the best word matches it allows
        have = {p.unit_id for p in pointers}
        more = bm25.top_with_scores(args["query"], 2 * k, distinct=True, safe_mask=mask)[0]
        pointers += [pin.pointers[u] for u in more if u not in have][:k - len(pointers)]
    ids, groups = [p.unit_id for p in found.pointers], {}
    matched, about = dict(zip(ids, found.pointer_matched_terms)), dict(zip(ids, found.pointer_terms))
    for p in pointers:
        terms = about.get(p.unit_id) or reader._signature_terms(pin, bm25, p.unit_id, 4)
        cue = "; ".join(f"{label}: {', '.join(words)}" for label, words in (
            ("matches", list(matched.get(p.unit_id, ()))[:6]), ("about", [t for t in terms if t not in matched.get(p.unit_id, ())][:4])) if words)
        group = groups.setdefault(p.source_id, {"source_id": p.source_id, "modality": modality_of(p.source_id),
                                                "changed": p.source_id in bundle.changed, "spans": []})
        group["spans"].append(_entry(bundle, p, cue=cue))
    lost = {"terms_found_nowhere": list(found.zero_hit_terms)[:6]} if found.zero_hit_terms else {}
    out: dict[str, Any] = {"hits": list(groups.values()), **lost}
    if bridged:
        out["bridges"] = [_entry(bundle, p, near=[_entry(bundle, pin.pointers[u])["ptr_id"] for u in via])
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
            "landmarks": [_entry(bundle, first(i), spans=counts[i]) for i in sorted(counts, key=rank)[:args["k"]]],
            "active_conflicts": len(bundle.traces.conflict_trails), "active_notes": len(bundle.traces.agent_notes)}


def atlas_map(daemon: Any, bundle: Any, args: dict[str, Any], session: str) -> dict[str, Any]:
    import numpy as np

    args["k"] = max(1, min(20, args["k"]))
    if len(args["query"]) > MAX_QUERY_CHARS:
        raise ToolError("invalid_arguments", argument="query", expected=f"at most {MAX_QUERY_CHARS} characters")
    pin = bundle.pin
    if args["view"] != "search":
        records = bundle.traces.agent_notes if args["view"] == "notes" else bundle.traces.conflict_trails
        body: dict[str, Any] = {args["view"]: [
            {"id": r["id"], "label": r.get("label", r.get("channel")), "summary": r["summary"], "recorded_utc": r["wall_utc"],
             "pointers": [_entry(bundle, pin.pointers[u[1]]) for u in r["units"]]}
            for r in records[::-1] if args["modality"] == "all" or any(
                modality_of(u[0]) == args["modality"] for u in r["units"])][:args["k"]]}
    else:
        mask = pin._pos_safe_mask
        if args["modality"] != "all":
            mask = mask & np.array([modality_of(s) == args["modality"] for s in pin._src_names] or [False])[pin._pos_src_idx]
        body = (_search if args["query"].strip() else _landscape)(bundle, args, mask)
    payload = {"gen_cursor": bundle.cursor, "watch_state": daemon.watch_state(), "modality_counts": bundle.modalities,
               "coverage_gaps": bundle.coverage, **body}
    for name, keep in (("bridges", 3), ("top_dirs", 0), ("landmarks", 0), ("hits", 1), ("bridges", 0), ("hits", 0),
                       ("notes", 0), ("conflicts", 0)):  # least useful first, weakest last; requested bridges keep a share
        while len(payload.get(name, ())) > keep and not _fits(payload, MAP_BUDGET):
            last = payload[name][-1]
            nested = last.get("spans", last.get("pointers"))
            (nested if isinstance(nested, list) and len(nested) > 1 else payload[name]).pop()
            payload["truncated"] = True
    _require_current(daemon, bundle)
    return payload


def atlas_open(daemon: Any, bundle: Any, args: dict[str, Any], session: str) -> dict[str, Any]:
    p, limit = _resolve(bundle, args["pointer"]), max(1, min(16000, args["max_chars"]))
    if atlas.snapshot.is_withheld_path(p.source_id):
        raise ToolError("secret_refused", reason="the file name looks like a credential")
    derived, sid = atlas.snapshot.is_derived_pointer(p), p.source_id

    def stale(reason: str) -> ToolError:
        daemon.suspect(sid)
        return ToolError("stale_source", source_id=sid, reason=reason, hint="refresh_pending")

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
    _require_current(daemon, bundle)
    return {"gen_cursor": bundle.cursor, "ptr_id": args["pointer"], "source_id": sid, "locator": _where(p),
            "file_sha256": file_sha256, "span_sha256": hashlib.sha256(span).hexdigest(), "verified": True,
            "text": text[:limit], **({"truncated": True, "total_chars": len(text)} if len(text) > limit else {})}


def atlas_changes(daemon: Any, bundle: Any, args: dict[str, Any], session: str) -> dict[str, Any]:
    found = bundle.journal.query_since(args["since"].strip(), args["paths"])
    found["watch_state"], steps, cap = daemon.watch_state(), found["transitions"], 64
    for kind in ("affected_notes", "affected_conflicts"):
        found[kind] = list(dict.fromkeys(i for step in steps for i in step.get(kind, ())))

    def clipped(step: Mapping[str, Any]) -> dict[str, Any]:
        lost = {k: len(v) - cap for k, v in step.items() if isinstance(v, list) and len(v) > cap}
        return {**step, **{k: step[k][:cap] for k in lost}, **({"omitted": lost} if lost else {})}

    recent, payload = steps[-16:], found  # a long history keeps its newest steps, and the summary covers all of it
    while not _fits(payload, CHANGES_BUDGET) and cap:
        cap //= 2
        payload = {**clipped({**found, "transitions": []}), "transitions": [clipped(s) for s in recent],
                   "transitions_omitted": len(steps) - len(recent), "summary": found["summary"] and clipped(found["summary"])}
    _require_current(daemon, bundle)
    return payload


def atlas_trace(daemon: Any, bundle: Any, args: dict[str, Any], session: str) -> dict[str, Any]:
    refs = []
    for p in (_resolve(bundle, pointer) for pointer in args["pointers"]):
        entry = bundle.pin.source_obs[p.source_id]
        refs.append(UnitRef(p.source_id, int(p.unit_id), entry["occurrence_id"], atlas.snapshot.pointer_content_sha256(p),
                            entry["content_sha256"], entry.get("extractor_spec_sha256", "")))
    # A retry is the same event. So is the same note from two sessions, but not the same confirmation.
    once = [args["kind"], sorted(set(args["pointers"])), args["summary"], session if args["kind"] in (
        "confirmed", "dead_end") else ""]
    try:
        return daemon.record_trace(bundle.cursor, args["kind"], refs, json.dumps(once), args["summary"])
    except ValueError as exc:
        reason = getattr(exc, "reason", "invalid_trace")
        raise ToolError("secret_refused" if reason.startswith("secret") else reason,
                        current_cursor=daemon.bundle.cursor) from None


HANDLERS = {"atlas_map": atlas_map, "atlas_open": atlas_open, "atlas_changes": atlas_changes, "atlas_trace": atlas_trace}


class LivingSession:
    def __init__(self, daemon: Any, session: str):
        self.daemon, self.session = daemon, session

    def handle(self, msg: Any) -> dict[str, Any] | None:
        invalid = {"jsonrpc": "2.0", "id": None, "error": {"code": -32600, "message": "Invalid Request"}}
        if not isinstance(msg, dict) or msg.get("jsonrpc") != "2.0" or not isinstance(msg.get("method"), str):
            return invalid
        if "id" not in msg:
            return None  # a notification is never answered
        rid, params = msg["id"], msg.get("params") if isinstance(msg.get("params"), dict) else {}
        if type(rid) not in (str, int):
            return invalid
        try:
            return {"jsonrpc": "2.0", "id": rid, "result": self.reply(msg["method"], params)}
        except RpcError as exc:
            return {"jsonrpc": "2.0", "id": rid, "error": {"code": exc.code, "message": exc.message}}

    def reply(self, method: str, params: Mapping[str, Any]) -> dict[str, Any]:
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
            bundle = self.daemon.current_bundle(FIRST_INDEX_WAIT_S)
            if bundle is None:
                return _result({"error": "index_not_ready", "watch_state": self.daemon.watch_state(),
                                "hint": "the folder is still being indexed; retry shortly"}, is_error=True)
            return _result(HANDLERS[name](self.daemon, bundle, args, self.session))
        except ToolError as exc:
            return _result(exc.payload, is_error=True)
        except Exception as exc:  # the message could quote file content: only its type leaves the daemon
            print(f"{name} failed: {type(exc).__name__}: {exc}", file=sys.stderr)
            return _result({"error": "internal_error", "reason": type(exc).__name__}, is_error=True)
