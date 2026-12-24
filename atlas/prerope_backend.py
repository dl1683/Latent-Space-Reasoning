"""Tier-1 backend for `atlas.mcp_orient`: persisted Pre-RoPE INT8 KVzip blocks as latent memory.

  python -B -P -m atlas.mcp_orient --index <atlas_dir> --backend-factory atlas.prerope_backend:make_backend \
      --receipt-log <jsonl> --run-id <id>

Zero raw corpus reads: startup recomputes the build identity from the snapshot pointer table and the local
model config (never the corpus) and refuses a bank that does not match it. Every call runs Tier-0 first
(immutable leads), then ONE composed-bank pass over the top blocks; any failure returns the Tier-0 result
with a fallback receipt. Env: ATLAS_PREROPE_BANK_DIR (required), ATLAS_PREROPE_DEVICE (default cpu; CUDA also
needs the GPU bridge lease and runs under gpu_guard's thermal + host-RAM guard), ATLAS_PREROPE_TOP_BLOCKS,
ATLAS_PREROPE_MAX_NEW_TOKENS, ATLAS_PREROPE_MAX_TOTAL_TOKENS.
"""
from __future__ import annotations

import contextlib
import dataclasses
import functools
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import re
import stat
import time
from typing import Any, Callable
import weakref

import torch

from atlas.engine import OrientationResult

NAME = "tier1_prerope_kvzip"
MIN_FREE_VRAM_MIB = 10500.0
MAX_START_TEMP_C = 75.5
WITHDRAWN_MSG = "snapshot changed or withdrew; refusing stale output"
_WEIGHT_INDEXES = ("model.safetensors.index.json", "pytorch_model.bin.index.json")
_MODEL_FILES = ("config.json", "generation_config.json", "tokenizer_config.json", "tokenizer.json", "vocab.json",
                "merges.txt", *_WEIGHT_INDEXES)
_WEIGHT_SUFFIXES = (".safetensors", ".bin")
_METADATA_SUFFIXES = (".json", ".jsonl", ".txt", ".md", ".py", ".model", ".jinja", ".yaml", ".yml")
_PIN_SHARE_MODE = 0x1  # Win32 FILE_SHARE_READ only: no FILE_SHARE_WRITE, no FILE_SHARE_DELETE
_OPEN_LINK_ITSELF = 0x02200000  # Win32 FILE_FLAG_BACKUP_SEMANTICS | FILE_FLAG_OPEN_REPARSE_POINT
_JUNCTION_TAG = 0xA0000003  # Win32 IO_REPARSE_TAG_MOUNT_POINT; `stat` defines it on Windows only
_MAX_LINKS = 40  # per path, as in Linux path resolution


class SnapshotWithdrawn(RuntimeError):
    """Raised when the served snapshot (memory or disk) no longer matches the bank; never degraded to Tier-0."""


PROMPT = (
    "\n\nQuestion: {question}\n"
    "You are a local latent-memory orienter reading ONLY the composed corpus memory above.\n"
    "Output at most 4 concise lines in this exact format:\n"
    "MEMORY_FACTS: <specific constraints, symbols, numbers, or rules directly grounded in memory; say NONE if memory lacks relevant facts>\n"
    "GAPS: <specific facets, files, or cross-document rules NOT confirmed in memory that the agent must verify with Read/Grep>\n"
    "BRIDGE_QUERY: <3-8 exact keywords/symbols to find the missing hop or cross-file evidence>\n"
    "Never fabricate facts not present in memory.<|im_end|>\n"
    "<|im_start|>assistant\n<think>\n\n</think>\n"
)


def _snapshot_pointer_digest(snap: Any) -> str:
    h = hashlib.sha256()
    h.update(f"epoch={snap.epoch_id}|ver={int(snap.data_version)}\n".encode("utf-8"))
    for uid in sorted(int(u) for u in snap.active_ids):
        p = snap.pointers[uid]
        h.update(
            f"{uid}|{p.source_id}|{int(p.byte_start)}:{int(p.byte_end)}|"
            f"{int(p.line_start)}:{int(p.line_end)}|{p.sha256 or ''}\n".encode("utf-8")
        )
    return h.hexdigest()


def _file_sha256(path: Path) -> str:
    """Streaming content digest through one reused 1 MiB buffer (weight shards are never held in RAM)."""
    h, buf = hashlib.sha256(), bytearray(1 << 20)
    view = memoryview(buf)
    with open(path, "rb", buffering=0) as fh:
        while n := fh.readinto(buf):
            h.update(view[:n])
    return h.hexdigest()


def _cache_repo(root: Path) -> Path | None:
    """The repo directory of a Hugging Face cache snapshot (models--*/snapshots/<rev>), None for any other `root`."""
    repo = root.parent.parent
    return repo if root.parent.name == "snapshots" and repo.name.startswith("models--") else None


def _resolve_model_file(root: Path, name: str, *, weights: bool = False) -> Path:
    """Link-free path of `name` under the resolved model `root`. The target must be an existing regular file inside
    `root` or, for a Hugging Face cache snapshot, that same repo's blobs directory. With `weights`, `name` must be a
    weight file with content, and so must its target: a weight suffix, or a cache blob named by its bare hex digest."""
    try:
        target = (root / name).resolve(strict=True)
        st = target.stat()
    except (OSError, RuntimeError) as exc:  # missing, broken link or link loop
        raise ValueError(f"missing model file or broken link: {name!r} ({type(exc).__name__})") from exc
    if not stat.S_ISREG(st.st_mode):
        raise ValueError(f"model file is not a regular file: {name!r}")
    if weights and not name.lower().endswith(_WEIGHT_SUFFIXES):
        raise ValueError(f"weight index references a non-weight file: {name!r}")
    if weights and st.st_size <= 0:
        raise ValueError(f"empty model weight file: {name!r}")
    repo = _cache_repo(root)
    is_blob = repo is not None and target.is_relative_to(repo / "blobs")
    if not (target.is_relative_to(root) or is_blob):
        raise ValueError(f"model file links outside its model directory or cache blobs: {name!r}")
    if weights and not (target.name.lower().endswith(_WEIGHT_SUFFIXES)
                        or (is_blob and re.fullmatch(r"[0-9a-fA-F]+", target.name))):
        raise ValueError(f"weight name resolves to a non-weight file: {name!r}")
    return target


def _file_id(path: Path) -> tuple[int, int]:
    st = os.stat(path)
    return st.st_dev, st.st_ino


def _index_shards(index_name: str, raw: bytes) -> set[str]:
    """Every shard path a weight index references; malformed or empty maps and unsafe paths raise ValueError."""
    try:
        weight_map = json.loads(raw)["weight_map"]
    except (ValueError, KeyError, TypeError) as exc:
        raise ValueError(f"malformed weight index {index_name}: {type(exc).__name__}") from exc
    if not isinstance(weight_map, dict) or not weight_map:
        raise ValueError(f"malformed weight index {index_name}: empty or non-object weight_map")
    shards: set[str] = set()
    for shard in weight_map.values():
        # Relative POSIX names only: no absolute path, drive, backslash, or empty / "." / ".." component.
        if (not isinstance(shard, str) or any(c in shard for c in "\\:\0")
                or any(part in ("", ".", "..") for part in shard.split("/"))):
            raise ValueError(f"unsafe shard path in {index_name}: {shard!r}")
        shards.add(shard)
    return shards


def _model_layout(root: Path) -> tuple[list[tuple[str, Path, str | None]], list[tuple[str, Path]]]:
    """Files the fingerprint covers under the resolved `root`: (name, target, digest if already read) of the config,
    tokenizer and index files, then (name, target) of every top-level weight file and index-referenced shard.

    A directory without a loadable weight layout (model.safetensors, pytorch_model.bin or a weight index), a missing,
    empty or non-weight shard (one sharing its file with a top-level metadata name included), or an unsafe link raises
    ValueError."""
    entries = os.listdir(root)
    shards = {n for n in entries if n.lower().endswith(_WEIGHT_SUFFIXES)}
    loadable = not shards.isdisjoint(("model.safetensors", "pytorch_model.bin"))
    metadata: list[tuple[str, Path, str | None]] = []
    for fname in _MODEL_FILES:
        if not os.path.lexists(root / fname):  # a broken link is refused below, never treated as absent
            continue
        path = _resolve_model_file(root, fname)
        if fname in _WEIGHT_INDEXES:
            with open(path, "rb") as fh:  # one read: the bytes parsed are the bytes hashed
                raw = fh.read()
            shards |= _index_shards(fname, raw)
            loadable = True
            metadata.append((fname, path, hashlib.sha256(raw).hexdigest()))
        else:
            metadata.append((fname, path, None))
    if not loadable:
        raise ValueError(f"no loadable model weights (single file or weight index) in {root}")
    weights = [(name, _resolve_model_file(root, name, weights=True)) for name in sorted(shards)]
    # A hard link, or a cache blob both names link to, carries no suffix that would tell: compare file identities.
    metadata_ids = {_file_id(path) for _, path, _ in metadata}
    for entry in entries:
        if entry.lower().endswith(_METADATA_SUFFIXES):
            with contextlib.suppress(OSError):  # an uncovered broken link aliases nothing
                metadata_ids.add(_file_id(root / entry))
    for name, path in weights:
        if _file_id(path) in metadata_ids:
            raise ValueError(f"weight name resolves to a non-weight file: {name!r}")
    return metadata, weights


def _model_fingerprint(model_dir: Path) -> str:
    """Digest of the model path plus the CONTENT of every file in its `_model_layout` (never size / mtime)."""
    root = model_dir.resolve()
    metadata, shards = _model_layout(root)
    h = hashlib.sha256()
    h.update(f"{root}\n".encode("utf-8"))
    for name, path, digest in metadata:
        h.update(f"{name}:{digest or _file_sha256(path)}\n".encode("utf-8"))
    for name, path in shards:
        h.update(f"shard:{name}:{_file_sha256(path)}\n".encode("utf-8"))
    return h.hexdigest()


def _open_pinned(path: Path) -> Any:
    """Unbuffered read handle on `path`. On Windows it shares read access only, so while it is open the OS refuses to
    write, truncate, replace, rename or delete the file, and is itself refused while any writer has the file open."""
    if os.name != "nt":
        return open(path, "rb", buffering=0)
    import _winapi
    import msvcrt

    handle = _winapi.CreateFile(str(path), _winapi.GENERIC_READ, _PIN_SHARE_MODE, 0, _winapi.OPEN_EXISTING, 0, 0)
    try:
        fd = msvcrt.open_osfhandle(handle, os.O_RDONLY | os.O_NOINHERIT)
    except BaseException:
        _winapi.CloseHandle(handle)
        raise
    try:
        return os.fdopen(fd, "rb", buffering=0)
    except BaseException:
        os.close(fd)  # the descriptor owns the handle by now
        raise


def _is_link(path: Path) -> bool:
    """True for a symlink and for a Windows junction."""
    st = os.lstat(path)
    return stat.S_ISLNK(st.st_mode) or getattr(st, "st_reparse_tag", 0) == _JUNCTION_TAG


def _link_state(path: Path) -> tuple[Any, ...]:
    """Where a link points and what its last change of any kind left behind. On Windows a junction can be retargeted in
    place without a trace in the `lstat` timestamps (`st_ctime` is its creation time), so that is the NTFS change time
    and, as that one can be set back, the change journal's sequence number. Without that number (the read fails, or the
    volume has recorded none for the link) such a change could go unseen: OSError, never a stand-in value."""
    if os.name != "nt":
        return os.readlink(path), os.lstat(path).st_ctime_ns
    import _winapi
    import ctypes

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    info = (ctypes.c_int64 * 5)()  # FILE_BASIC_INFO: creation, access, write and change time, attributes
    record, size = ctypes.create_string_buffer(1024), ctypes.c_ulong()  # USN_RECORD, version 2 or 3
    handle = _winapi.CreateFile(str(path), 0x80, 0x7, 0, _winapi.OPEN_EXISTING, _OPEN_LINK_ITSELF, 0)
    try:
        if not kernel32.GetFileInformationByHandleEx(ctypes.c_void_p(handle), 0, info, ctypes.sizeof(info)):
            raise ctypes.WinError(ctypes.get_last_error())
        usn, why = 0, "no change number recorded"
        if kernel32.DeviceIoControl(ctypes.c_void_p(handle), 0x000900EB, None, 0, record, len(record),
                                    ctypes.byref(size), None):  # FSCTL_READ_FILE_USN_DATA
            at = 24 if record.raw[4:6] == b"\x02\x00" else 40  # version 3 has 128-bit file ids before the number
            usn = int.from_bytes(record.raw[at:at + 8], "little")
        else:
            why = f"read failed with Win32 error {ctypes.get_last_error()}"
    finally:
        _winapi.CloseHandle(handle)
    if not usn:
        raise OSError(f"change journal has no evidence for link {path.name!r}: {why}")
    return os.readlink(path), info[3], usn


def _route(root: Path, name: str) -> list[Path]:
    """Every directory and link passed through to open `name` under the link-free `root`, following links one hop at a
    time; the last entry is the file itself."""
    here, route, links = root, [root], 0
    todo = list(reversed(Path(name).parts))
    while todo:
        part = todo.pop()
        here = here.parent if part == os.pardir else here / part  # `here` is link-free, an absolute part replaces it
        route.append(here)
        if _is_link(here):
            links += 1
            if links > _MAX_LINKS:
                raise ValueError(f"too many links in model file path: {name!r}")
            todo.extend(reversed(Path(os.readlink(here)).parts))
            here = here.parent
    return route


def _close_all(closers: list[Callable[[], None]]) -> None:
    """Release every pin: one that fails to close neither keeps the others nor hides the outcome of the call."""
    while closers:
        with contextlib.suppress(Exception):
            closers.pop()()


class _ModelPins:
    """Open handles on every file a model fingerprint covers, held while a reader loads (no content is copied).

    Windows: covered files cannot change while pinned (`_open_pinned`), nor can a link on the way to one be renamed or
    deleted. Everywhere, `verify()` also compares the identity and timestamps of each file and of every link and
    directory passed through on the way to it (`_route`, intermediate links included) with those at pin time. That
    catches what a handle cannot refuse: a file added to the model directory, or a link retargeted, then put back; and
    on POSIX, where nothing refuses a write, a change-and-restore of the content (it moves the inode's ctime).
    Directories above the model directory (for a cache snapshot, above its repo) are not watched: unrelated files come
    and go there."""

    def __init__(self, model_dir: Path) -> None:
        root = model_dir.resolve()
        closers: list[Callable[[], None]] = []
        self.close = weakref.finalize(self, _close_all, closers)  # idempotent; also runs if never closed explicitly
        try:
            layout = _model_layout(root)
            self._targets: list[tuple[Any, Path]] = []
            for _, target, *_ in (*layout[0], *layout[1]):
                fh = _open_pinned(target)
                closers.append(fh.close)
                self._targets.append((fh, target))
            watched = self._watched(root, layout)
            if os.name == "nt":
                for path in watched:
                    if _is_link(path):
                        closers.append(self._pin_link(path))
            self._signatures = {path: self._signature(path) for path in watched}
            if _model_layout(root) != layout or self._watched(root, layout) != watched:
                raise ValueError("model layout changed while it was being pinned")
            self.verify()
        except BaseException:
            self.close()
            raise

    @staticmethod
    def _watched(root: Path, layout: tuple[list[Any], list[Any]]) -> set[Path]:
        """The model directory (with its cache repo) and everything on the route to each file of `layout`."""
        top = _cache_repo(root) or root
        above = {_file_id(path) for path in top.parents}  # by identity: an absolute link may spell them differently
        watched = {root, *(path for path in root.parents if path.is_relative_to(top))}
        for name, target, *_ in (*layout[0], *layout[1]):
            route = _route(root, name)
            if not os.path.samefile(route[-1], target):
                raise ValueError(f"{name!r} was redirected while it was being pinned")
            watched |= {target, *(path for path in route if _is_link(path) or _file_id(path) not in above)}
        return watched

    @staticmethod
    def _pin_link(path: Path) -> Callable[[], None]:
        """Hold a Windows link itself open under the pin share mode; returns what releases it."""
        import _winapi

        return functools.partial(_winapi.CloseHandle, _winapi.CreateFile(
            str(path), _winapi.GENERIC_READ, _PIN_SHARE_MODE, 0, _winapi.OPEN_EXISTING, _OPEN_LINK_ITSELF, 0))

    @staticmethod
    def _signature(path: Path) -> tuple[Any, ...]:
        st = os.lstat(path)
        signature = st.st_dev, st.st_ino, st.st_mode, st.st_size, st.st_mtime_ns, st.st_ctime_ns
        return (*signature, *_link_state(path)) if _is_link(path) else signature

    def verify(self) -> None:
        """Raise unless every pinned path still is the very file, link or directory it was when pinned."""
        for path, signature in self._signatures.items():
            if self._signature(path) != signature:
                raise ValueError(f"{path.name!r} was modified or replaced while pinned")
        for fh, target in self._targets:
            if not os.path.samestat(os.fstat(fh.fileno()), os.lstat(target)):
                raise ValueError(f"{target.name!r} is no longer the pinned file")


def _build_identity(*, snap: Any, model_dir: Path, mean_keep: int, max_per_head: int, max_block_tokens: int,
                    max_units_per_block: int) -> tuple[dict[str, Any], str]:
    ident = {
        "snapshot_pointer_digest": _snapshot_pointer_digest(snap),
        "snapshot_epoch_id": str(snap.epoch_id),
        "snapshot_data_version": int(snap.data_version),
        "snapshot_n_active": int(len(list(snap.active_ids))),
        "model_path": str(model_dir.resolve()),
        "model_fingerprint": _model_fingerprint(model_dir),
        "mean_keep": int(mean_keep),
        "max_per_head": int(max_per_head),
        "max_block_tokens": int(max_block_tokens),
        "max_units_per_block": int(max_units_per_block),
    }
    return ident, hashlib.sha256(json.dumps(ident, sort_keys=True).encode("utf-8")).hexdigest()


def _admit_host_bytes(nbytes: int, label: str) -> None:
    """Fail closed BEFORE host allocation: live host RAM (which already counts every block loaded so far)
    plus `nbytes` must stay below the workstation RAM admit ceiling (52 GiB pacing threshold)."""
    from atlas.gpu_guard import admit_host_ram_allocation

    admit_host_ram_allocation(int(nbytes), label)


def _load_and_validate_block(pt_path: Path, *, blk: dict[str, Any], build_identity_sha256: str,
                             source_manifest_sha256: str) -> dict[str, Any] | None:
    # Size, RAM admission and deserialization all go through ONE open handle (no exists/stat/load TOCTOU).
    try:
        fh = open(pt_path, "rb")
    except OSError:
        return None
    with fh:
        _admit_host_bytes(os.fstat(fh.fileno()).st_size, f"deserializing block {blk['block_id']}")  # raises
        try:
            packed = torch.load(fh, map_location="cpu", weights_only=True)
        except Exception:
            return None
    if not isinstance(packed, dict) or packed.get("build_identity_sha256") != build_identity_sha256:
        return None
    if packed.get("source_manifest_sha256") != source_manifest_sha256:
        return None
    if packed.get("block_id") != blk["block_id"] or packed.get("source_id") != blk["source_id"]:
        return None
    if not isinstance(packed.get("source_unit_ids"), tuple) or list(packed["source_unit_ids"]) != list(blk["source_unit_ids"]):
        return None
    if any(not isinstance(packed.get(n), torch.Tensor) for n in ("k_q", "v_q", "k_s", "v_s", "lengths", "rel_pos", "unit_ids")):
        return None
    if packed["k_q"].ndim != 2 or packed["v_q"].ndim != 2 or packed["lengths"].ndim != 2:
        return None
    if packed["rel_pos"].ndim != 1 or packed["unit_ids"].ndim != 1:
        return None
    n = int(packed["k_q"].shape[0])
    if (int(packed["v_q"].shape[0]) != n or int(packed["rel_pos"].shape[0]) != n
            or int(packed["unit_ids"].shape[0]) != n or int(packed["lengths"].sum().item()) != n):
        return None
    for s_key in ("k_s", "v_s"):
        sc = packed[s_key]
        if not bool(torch.isfinite(sc).all()) or not bool((sc > 0).all()):
            return None
    return packed if int(packed.get("orig_body_len", 0)) >= 1 else None


def _composed_geometry(reader: Any, blocks: list[dict[str, Any]]) -> tuple[int, int]:
    """Exact `(pad_len, pos_offset)` of a composed list of pruned blocks."""
    sink = int(reader.sink_len)
    if not blocks:
        return sink, sink
    max_body = int(torch.stack([b["lengths"] for b in blocks], dim=0).sum(dim=0).max().item())
    return sink + max_body, sink + sum(int(b["orig_body_len"]) for b in blocks)


def _estimate_compose_vram_mib(reader: Any, pad_len: int, q_toks: int, max_new_tokens: int) -> float:
    cfg = reader.model.config
    n_kv = int(getattr(cfg, "num_key_value_heads", 8))
    head_dim = int(getattr(cfg, "head_dim", getattr(cfg, "hidden_size", 2560) // int(getattr(cfg, "num_attention_heads", 32))))
    kv_bytes = int(reader.n_layers) * n_kv * (pad_len + q_toks + max_new_tokens) * head_dim * 2 * 2
    return (kv_bytes * 4.5) / (1024.0 * 1024.0) + 768.0


def _fit_blocks_to_budget(reader: Any, blocks: list[dict[str, Any]], q_toks: int, max_new_tokens: int, max_total: int,
                          *, free_vram_mib: float | None = None) -> tuple[list[dict[str, Any]], float]:
    kept = list(blocks)
    while kept:
        pad_len, pos_offset = _composed_geometry(reader, kept)
        req = _estimate_compose_vram_mib(reader, pad_len, q_toks, max_new_tokens)
        if max(pad_len, pos_offset) + q_toks + max_new_tokens <= max_total and (free_vram_mib is None or req <= free_vram_mib):
            return kept, req
        kept.pop()
    return [], 0.0


def _env_int(name: str, default: int, lo: int, hi: int | None = None) -> int:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        v = int(raw)
    except ValueError:
        raise ValueError(f"{name} must be an integer, got {raw!r}") from None
    if v < lo or (hi is not None and v > hi):
        raise ValueError(f"{name} must be in [{lo}, {hi if hi is not None else 'inf'}], got {v}")
    return v


def _bridge_query(text: str) -> str:
    m = re.search(r"BRIDGE_QUERY\s*:\s*(.+)", text, flags=re.IGNORECASE)
    q = m.group(1).strip().strip("\"'") if m else ""
    return "" if q.upper() in ("", "NONE", "N/A") else q[:140]


class PreRopeBackend:
    kind = "tier1"
    name = NAME
    _reader: Any = None  # verified CPU reader, cached only while calls succeed
    _reader_pins: _ModelPins | None = None  # held exactly as long as `_reader`, whose weights stay memory-mapped

    def __init__(self, atlas: Any, bank_dir: str | Path, *, device: str, top_blocks: int = 4, max_new_tokens: int = 96,
                 max_total_tokens: int = 6144, index: str | Path | None = None,
                 _reader_factory: Callable[[], Any] | None = None) -> None:
        if not (device in ("cpu", "cuda") or re.fullmatch(r"cuda:\d+", device)):
            raise ValueError(f"device must be 'cpu', 'cuda' or 'cuda:<index>', got {device!r}")
        if top_blocks < 1 or not 1 <= max_new_tokens <= 256 or max_total_tokens < 1024:
            raise ValueError("require top_blocks >= 1, max_new_tokens in [1, 256], max_total_tokens >= 1024")
        self.atlas, self.device = atlas, device
        self.index_dir = Path(index).resolve() if index is not None else None
        self.top_blocks, self.max_new_tokens, self.max_total_tokens = top_blocks, max_new_tokens, max_total_tokens
        bank_dir = Path(bank_dir).resolve()
        manifest = bank_dir / "block_manifest.json"
        try:
            bm = json.loads(manifest.read_text(encoding="utf-8"))
            ident, self.source_manifest_sha256 = bm["build_identity"], str(bm["source_manifest_sha256"])
            self.build_identity_sha256 = str(bm["build_identity_sha256"])
            specs, stage_subdir = list(bm["blocks"]), str(bm["stage_subdir"])
            model_dir = Path(ident["model_path"])
            settings = {n: int(ident[n]) for n in ("mean_keep", "max_per_head", "max_block_tokens", "max_units_per_block")}
        except FileNotFoundError:
            raise FileNotFoundError(f"missing {manifest}") from None
        except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
            raise ValueError(f"malformed {manifest}: {exc}") from exc
        if not model_dir.is_dir():
            raise FileNotFoundError(f"model directory from manifest not found: {model_dir}")
        self.model_dir = model_dir.resolve()  # link-free: a link above it retargeted later never redirects a load
        snap = atlas.snapshot
        self.snapshot_digest = _snapshot_pointer_digest(snap)
        current_ident, current = _build_identity(snap=snap, model_dir=model_dir, **settings)
        if current != self.build_identity_sha256:
            raise ValueError("build_identity_sha256 mismatch: snapshot or model changed since the bank was built")
        self.model_fingerprint = str(current_ident["model_fingerprint"])
        self.stage_dir = (bank_dir / stage_subdir).resolve()
        if not self.stage_dir.is_dir() or not self.stage_dir.is_relative_to(bank_dir):
            raise FileNotFoundError(f"staged bank directory missing or outside bank dir: {self.stage_dir}")
        self._blocks: dict[str, dict[str, Any]] = {}
        self._uid_to_block: dict[int, str] = {}
        for b in specs:
            bid = str(b["block_id"])
            if not re.fullmatch(r"[A-Za-z0-9_-]+", bid) or bid in self._blocks:
                raise ValueError(f"invalid or duplicate block_id {bid!r}")
            if not (self.stage_dir / f"{bid}.pt").exists():
                raise FileNotFoundError(f"incomplete staged bank: missing {bid}.pt")
            self._blocks[bid] = b
            self._uid_to_block.update({int(u): bid for u in b["source_unit_ids"]})
        for bid, b in self._blocks.items():  # fail closed on any corrupt / foreign block at startup
            if self._load_block(bid) is None:
                raise ValueError(f"block {bid} failed startup validation (corrupt or identity/manifest mismatch)")
        self._default_reader = _reader_factory is None
        self._reader_factory = self._load_reader if _reader_factory is None else _reader_factory

    def close(self) -> None:
        """Release the cached reader and the pins on its model files. Idempotent; a later orient() loads anew."""
        reader, pins = self._reader, self._reader_pins
        self._reader = self._reader_pins = None
        try:
            if reader is not None and hasattr(reader, "close"):
                reader.close()
        finally:
            if pins is not None:
                pins.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:  # nobody can handle it here; the pins are released either way
            pass

    def _load_block(self, bid: str) -> dict[str, Any] | None:
        return _load_and_validate_block(self.stage_dir / f"{bid}.pt", blk=self._blocks[bid],
                                        build_identity_sha256=self.build_identity_sha256,
                                        source_manifest_sha256=self.source_manifest_sha256)

    def _fence(self) -> None:
        """Fail closed unless BOTH the in-memory and the on-disk snapshot still match the bank's pointer digest."""
        if _snapshot_pointer_digest(self.atlas.snapshot) != self.snapshot_digest:
            raise SnapshotWithdrawn(WITHDRAWN_MSG)
        if self.index_dir is not None:
            from atlas.snapshot import AtlasSnapshot

            if not self.index_dir.exists():
                raise SnapshotWithdrawn(WITHDRAWN_MSG)
            try:
                on_disk = _snapshot_pointer_digest(
                    AtlasSnapshot.load(self.index_dir, mmap=True, load_dense=False)
                )
            except Exception as exc:
                raise SnapshotWithdrawn(WITHDRAWN_MSG) from exc
            if on_disk != self.snapshot_digest:
                raise SnapshotWithdrawn(WITHDRAWN_MSG)

    @contextlib.contextmanager
    def _pinned_model(self):
        """Pins on the validated model files around a reader load and its use, or None when no reader will be loaded.

        The files are hashed only once pinned, before the GPU lease is taken. A CPU reader maps its weights from disk
        lazily, so the pins of a reader that ends up cached are kept with it instead of being closed here, and the
        reader is dropped and loaded anew if its files were touched since (possible only where pins cannot lock). If
        that cannot be told (e.g. an unreadable change journal), it is dropped and this call fails: only a later call
        may load again."""
        if self._reader is not None and self._reader_pins is not None:  # CPU only: a CUDA reader is never cached
            try:
                self._reader_pins.verify()
            except (OSError, ValueError) as exc:
                with contextlib.suppress(Exception):  # never replaces the reason; the pins are released either way
                    self.close()
                if isinstance(exc, OSError):  # no evidence either way: never retried within the call
                    raise
            else:
                yield None
                return
        when = "since startup validation; refusing reader load"
        try:
            pins = _ModelPins(self.model_dir)
        except (OSError, ValueError) as exc:  # includes a file some other process holds open for writing
            raise ValueError(f"model content changed or cannot be pinned {when}: {exc}") from exc
        try:
            self._revalidate_model(when)
            yield pins
        finally:
            if self._reader_pins is not pins:
                pins.close()

    def _revalidate_model(self, when: str, pins: _ModelPins | None = None) -> None:
        """Fail closed unless the model files still hash to the content this backend was validated against and, with
        `pins`, were never touched since they were pinned (a change that was undone again included)."""
        try:
            changed = "" if _model_fingerprint(self.model_dir) == self.model_fingerprint else "content digest mismatch"
            if pins is not None and not changed:
                pins.verify()
        except (OSError, ValueError) as exc:  # a covered file vanished or its layout became invalid
            changed = str(exc) or repr(exc)
        if changed:
            raise ValueError(f"model content changed {when}: {changed}")

    def _load_reader(self, after_model_load: Callable[[], None] | None = None) -> Any:
        from atlas.kv_reader import CHAT_SINK_PREFIX, NativeKvReader

        return NativeKvReader(str(self.model_dir), device=self.device, sink_prefix=CHAT_SINK_PREFIX,
                              after_model_load=after_model_load)

    @contextlib.contextmanager
    def _burst(self):
        """Exclusive GPU lock + fail-closed thermal guard on CUDA; a no-op on CPU."""
        if not self.device.startswith("cuda"):
            yield None
            return
        from atlas.gpu_guard import GpuThermalGuard, cuda_admission

        with cuda_admission(self.device) as idx:  # exclusive lease; ordinal resolved only once it is held
            with GpuThermalGuard(
                gpu_index=idx, max_temp_c=MAX_START_TEMP_C, soft_temp_c=71.0, resume_temp_c=68.5,
                max_burst_seconds=360.0, require_ac=True,
            ) as guard:
                try:
                    yield guard
                finally:
                    torch.cuda.empty_cache()

    def _preload_gate(self, guard: Any) -> None:
        """Pace host RAM / thermals, then refuse BEFORE any model load unless AC is online, temp < 75.5C and
        >= 10500 MiB VRAM is free."""
        guard.pace()  # pre-allocation pacing (52/50 GiB host-RAM hysteresis, 56 GiB hard abort)
        t = guard.checkpoint("before_model_load", force_poll=True)
        if t.ac_online is not True or not t.temp_c < MAX_START_TEMP_C:
            raise RuntimeError(f"GPU not ready (ac_online={t.ac_online}, temp={t.temp_c}C); refusing model load")
        guard.pace()  # honor a pause the forced poll just latched (thermal or host RAM) before allocating
        ram = guard._read_ram("before_model_load")
        if guard.pace_ram_gib is not None and ram >= guard.pace_ram_gib:
            raise RuntimeError(
                f"Host RAM {ram:.2f} GiB >= {guard.pace_ram_gib:.2f} GiB before model load; refusing CUDA allocation"
            )
        free = torch.cuda.mem_get_info(torch.device(self.device))[0] / 2**20
        if free < MIN_FREE_VRAM_MIB:
            raise RuntimeError(f"free VRAM {free:.0f} MiB < {MIN_FREE_VRAM_MIB:.0f} MiB; refusing model load")

    def _receipt(self, status: str, admitted: list[str], used: list[str], budget: dict[str, Any],
                 reader_invocations: int | None = None) -> dict[str, Any]:
        fallback = status == "fallback"
        return {
            "actual_backend": self.name, "source_manifest_id": self.source_manifest_sha256,
            "pin_identity": self.build_identity_sha256, "admitted_items": admitted, "used_items": used,
            "reader_invocations": (0 if fallback else 1) if reader_invocations is None else int(reader_invocations),
            "status": status, "fallback": fallback,
            "raw_source_reads": 0, "latent_steps": 0,
            "memory_budget": {"max_total_tokens": self.max_total_tokens, **budget},
        }

    def orient(self, query: str, *, k: int, hop2_quota: int, max_per_source: int) -> tuple[OrientationResult, dict[str, Any]]:
        """Tier-0 leads plus latent memory, with a receipt. The cached reader and its pins outlive only a call that used
        them successfully: a fallback, a withdrawal or any other error, wherever it occurs, releases both."""
        succeeded = False
        try:
            self._fence()
            base = self.atlas.orient(query, k=k, sig_2hop=False, hop2_quota=0, max_per_source=max_per_source)
            prog: dict[str, Any] = {"admitted": [], "used": [], "reader_invocations": 0}
            try:
                out = self._orient_with_memory(query, base, k, hop2_quota, max_per_source, prog)
            except SnapshotWithdrawn:
                raise
            except (OSError, RuntimeError, ValueError) as exc:
                reason = f"{type(exc).__name__}: {exc}"[:240]
                out = base, self._receipt("fallback", prog["admitted"], prog["used"],
                                          {"pad_len": 0, "pos_offset": 0, "est_vram_mib": 0.0, "reason": reason},
                                          reader_invocations=prog["reader_invocations"])
            self._fence()  # discard BOTH tiers if the snapshot moved during generation
            succeeded = not out[1]["fallback"]
            return out
        finally:
            if not succeeded:
                with contextlib.suppress(Exception):  # never hides the outcome; the pins are released either way
                    self.close()

    def _orient_with_memory(self, query: str, base: OrientationResult, k: int, hop2_quota: int,
                            max_per_source: int, prog: dict[str, Any]) -> tuple[OrientationResult, dict[str, Any]]:
        bids: list[str] = []
        for p in base.pointers:
            bid = self._uid_to_block.get(int(p.unit_id))
            if bid and bid not in bids:
                bids.append(bid)
            if len(bids) >= self.top_blocks:
                break
        loaded = []
        for bid in bids:
            blk = self._load_block(bid)
            if blk is None:
                raise ValueError(f"block {bid} missing or failed validation")
            loaded.append(blk)
        if not loaded:
            raise ValueError("no persisted block covers the Tier-0 pointers")
        cuda = self.device.startswith("cuda")
        deferred_err: tuple[type[Exception], str] | None = None
        notes = ""
        attr: dict[int, float] = {}
        used: list[str] = []
        pos_offset = pad_len = 0
        est_mib = 0.0
        fitted: list[dict[str, Any]] = []
        with self._pinned_model() as pins, self._burst() as guard:  # pinned and hashed before taking the GPU lease
            reader = None
            succeeded = False
            try:
                if cuda:  # never retain a live CUDA reader past the GPU lock
                    self._preload_gate(guard)
                    post_load_checked = False

                    def _post_load() -> None:
                        nonlocal post_load_checked
                        # Every model file has been read by now: re-check, so content swapped while the reader was
                        # loading (even if since restored) never computes. Before the guard gate, which must directly
                        # precede compute.
                        self._revalidate_model("during reader load; refusing reader compute", pins)
                        guard.checkpoint("after_model_load", force_poll=True)
                        guard.pace()  # a post-load latch (e.g. host RAM >= pace) pauses BEFORE any compute
                        post_load_checked = True

                    if self._default_reader:  # gate runs inside the constructor, before the sink prefill
                        reader = self._load_reader(after_model_load=_post_load)
                    else:
                        reader = self._reader_factory()
                    if not post_load_checked:
                        _post_load()
                else:
                    reader = self._reader
                    if reader is None:
                        reader = self._reader_factory()
                        self._revalidate_model("during reader load; refusing reader compute", pins)
                        self._reader, self._reader_pins = reader, pins  # cached only once verified; else closed below
                prompt = PROMPT.format(question=query.strip())
                q_toks = len(reader.tokenizer(prompt, add_special_tokens=False)["input_ids"])
                free = torch.cuda.mem_get_info(torch.device(self.device))[0] / 2**20 if guard is not None else None
                fitted, est_mib = _fit_blocks_to_budget(reader, loaded, q_toks, self.max_new_tokens, self.max_total_tokens,
                                                        free_vram_mib=free)
                if not fitted:
                    raise ValueError("no block fits the sequence/VRAM budget")
                prog["admitted"] = bids[: len(fitted)]
                bank = vis = bias = uid_pad = None
                try:
                    if guard is not None:
                        guard.pace()  # a trip or latch since the post-load gate (sink prefill, fitting) refuses compose
                    bank, vis, bias, uid_pad = reader.compose_prerope_blocks(fitted, preserve_positions=True)
                    if guard is not None:
                        guard.checkpoint("after_compose", force_poll=True)
                        guard.pace()  # same pause gate before generation allocates or computes
                    self._fence()  # re-check custody after compose BEFORE starting generation
                    pos_offset = int(reader.sink_len) + sum(int(b["orig_body_len"]) for b in fitted)
                    pad_len = int(bank[2])
                    reader._check_seq_limit(max(pad_len, pos_offset) + q_toks + self.max_new_tokens, self.max_total_tokens)
                    visible = vis.cpu()
                    visible_blocks = [
                        bid for bid, blk in zip(bids, fitted)
                        if bool((torch.isin(uid_pad, torch.tensor(list(blk["source_unit_ids"]), dtype=uid_pad.dtype)) & visible).any())
                    ]
                    prog["reader_invocations"] = 1
                    notes, attr = self._generate(
                        reader, bank, vis, bias, uid_pad, prompt, pos_offset, guard,
                        on_prefill=lambda: prog.__setitem__("used", list(visible_blocks)),
                    )
                    used = list(visible_blocks)
                    prog["used"] = used
                    succeeded = True
                finally:
                    bank = vis = bias = uid_pad = None
            except SnapshotWithdrawn:
                deferred_err = (SnapshotWithdrawn, WITHDRAWN_MSG)
            except (OSError, RuntimeError, ValueError) as exc:
                # Strip traceback frame references to intermediate CUDA tensors before lock release.
                deferred_err = (type(exc), str(exc))
            finally:
                # Only the verified CPU reader is kept, and only if this call succeeded: any failure releases it with
                # its pins. A CUDA reader is released BEFORE the GPU lock is dropped, on success and on every error.
                try:
                    if reader is self._reader:
                        if not succeeded:
                            self.close()
                    elif reader is not None and hasattr(reader, "close"):
                        reader.close()
                except Exception:
                    if succeeded:  # otherwise a failure is already in flight or deferred: never replace it
                        raise
                finally:
                    reader = None
                    if cuda:
                        gc.collect()
                        torch.cuda.empty_cache()
        if deferred_err is not None:
            raise deferred_err[0](deferred_err[1])
        admitted = bids[: len(fitted)]
        result = self._merge(query, base, notes, attr, k, hop2_quota, max_per_source, len(fitted), pos_offset, pad_len)
        status = "ok" if len(fitted) == len(bids) else "partial_memory"
        budget = {"pad_len": pad_len, "pos_offset": pos_offset, "est_vram_mib": round(float(est_mib), 1)}
        return result, self._receipt(status, admitted, used, budget)

    def _generate(self, reader: Any, bank: Any, vis: Any, bias: Any, uid_pad: Any, prompt: str, pos_offset: int,
                  guard: Any, *, on_prefill: Any = None) -> tuple[str, dict[int, float]]:
        hooks: list[Any] = []
        last = [time.perf_counter()]
        cuda_dev = torch.device(self.device) if self.device.startswith("cuda") else None

        def _duty(_m: Any, _a: Any, _kw: Any) -> None:
            if cuda_dev is not None and torch.cuda.is_available():
                torch.cuda.synchronize(cuda_dev)
            el = time.perf_counter() - last[0]
            guard.pace(sleep_s=0.6, max_wait_s=60.0, duty_sleep_s=0.85 * el)
            last[0] = time.perf_counter()

        if guard is not None:  # smooth duty pacing through prefill and decode, every 4th layer
            hooks = [layer.register_forward_pre_hook(_duty, with_kwargs=True)
                     for li, layer in enumerate(reader.model.model.layers) if li % 4 == 3]
        try:
            return self._generate_inner(reader, bank, vis, bias, uid_pad, prompt, pos_offset, guard, on_prefill=on_prefill)
        finally:
            for h in hooks:
                h.remove()

    def _generate_inner(self, reader: Any, bank: Any, vis: Any, bias: Any, uid_pad: Any, prompt: str, pos_offset: int,
                        guard: Any, *, on_prefill: Any = None) -> tuple[str, dict[int, float]]:
        from atlas.native_generate import generate_from_bank

        hw = (vis.sum(dim=-1) - reader.sink_len).float().cpu()
        snap: list[Any] | None = None
        cuda_dev = torch.device(self.device) if self.device.startswith("cuda") else None

        with reader.kv_bias(vis, bias), contextlib.ExitStack() as rec_stack:
            acc = rec_stack.enter_context(reader.record_kv_attention(int(bank[2]), respect_kv_mask=True))

            def _cb(label: str) -> None:
                nonlocal snap
                if label == "native_query_prefill" and snap is None:
                    if on_prefill is not None:
                        on_prefill()
                    snap = [a.clone() for a in acc]
                    rec_stack.close()  # unhook the FP32 recorder right after prefill: zero decode overhead
                if guard is not None:
                    if cuda_dev is not None and torch.cuda.is_available():
                        torch.cuda.synchronize(cuda_dev)
                    guard.pace(sleep_s=0.6, max_wait_s=60.0)

            res = generate_from_bank(reader, bank, prompt, max_new_tokens=self.max_new_tokens, stop_at_newline=False,
                                     decode_chunk=8, checkpoint_fn=_cb, position_offset=pos_offset)
            att = torch.stack(snap if snap is not None else list(acc)).cpu()
        return str(res["text"]), reader.attribute_units_from_attention(att, uid_pad, hw, reduce="sum")

    def _merge(self, query: str, base: OrientationResult, notes: str, attr: dict[int, float], k: int, hop2_quota: int,
               max_per_source: int, n_blocks: int, pos_offset: int, pad_len: int) -> OrientationResult:
        """Append novel active Tier-1 pointers into trailing slots; Tier-0 order is kept, total never exceeds k."""
        snap = self.atlas.snapshot
        free = max(0, k - len(base.pointers))
        max_take = max(free, min(hop2_quota, 3, max(0, k - 1)))
        seen = {int(p.unit_id) for p in base.pointers}
        novel: list[tuple[Any, str, float]] = []
        if max_take > 0:
            for uid, sc in attr.items():
                if len(novel) >= min(2, max_take):
                    break
                if int(uid) not in seen and snap._is_active(int(uid)) and math.isfinite(float(sc)):
                    novel.append((snap.pointers[int(uid)], "kv_attn_boost", round(float(sc), 6)))
                    seen.add(int(uid))
            if hop2_quota > 0 and len(novel) < max_take:
                bridge = _bridge_query(notes)
                if bridge:
                    extra = self.atlas.orient(
                        bridge, k=12, sig_2hop=False, hop2_quota=0, max_per_source=max_per_source,
                    )
                    n_bridge = 0
                    bridge_take = min(2, hop2_quota, max_take - len(novel))
                    for p in extra.pointers:
                        if n_bridge >= bridge_take:
                            break
                        if int(p.unit_id) not in seen and snap._is_active(int(p.unit_id)):
                            novel.append((p, "kv_bridge_hop2", 0.01))
                            seen.add(int(p.unit_id))
                            n_bridge += 1
        take = min(len(novel), max_take)
        keep = min(len(base.pointers), k - take)
        novel = novel[:take]
        text = base.orientation_text
        note = " ".join(notes.split())[:1200]
        if note:
            text += (f"\n\nTier-1 Persistent Latent KV Notes ({n_blocks} compressed Pre-RoPE blocks, {pos_offset} raw tokens "
                     f"-> {pad_len} live KV slots, zero raw disk reads):\n{note}")
        clear_provenance = {
            name: () for name in (
                "pointer_terms", "pointer_dup_counts", "sibling_sources", "pointer_matched_terms",
                "pointer_other_spans", "pointer_hot_bands", "pointer_indexed_lines", "pointer_lanes",
                "pointer_q_overlap", "pointer_obs", "pointer_edited_lines", "pointer_delta_status", "pointer_adds",
            )
        } if take > 0 or keep < len(base.pointers) else {}
        return dataclasses.replace(
            base, orientation_text=text,
            pointers=tuple(base.pointers[:keep]) + tuple(n[0] for n in novel),
            pointer_roles=tuple(base.pointer_roles[:keep]) + tuple(n[1] for n in novel),
            pointer_scores=tuple(base.pointer_scores[:keep]) + tuple(n[2] for n in novel),
            **clear_provenance,
        )


def make_backend(*, atlas: Any, index: Any, encoder: Any) -> PreRopeBackend:
    del encoder
    bank_dir = os.environ.get("ATLAS_PREROPE_BANK_DIR", "").strip()
    if not bank_dir:
        raise ValueError("ATLAS_PREROPE_BANK_DIR is required")
    device = os.environ.get("ATLAS_PREROPE_DEVICE", "").strip() or "cpu"  # CUDA only when explicitly requested
    return PreRopeBackend(
        atlas, bank_dir, device=device, index=index,
        top_blocks=_env_int("ATLAS_PREROPE_TOP_BLOCKS", 4, 1),
        max_new_tokens=_env_int("ATLAS_PREROPE_MAX_NEW_TOKENS", 96, 1, 256),
        max_total_tokens=_env_int("ATLAS_PREROPE_MAX_TOTAL_TOKENS", 6144, 1024),
    )
