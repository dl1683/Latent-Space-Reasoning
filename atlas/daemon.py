"""The background process that keeps one folder's index current, and the commands that start, show and stop it.

A daemon holds an operating-system lock on `<index>/daemon.lock` for its whole life and publishes its loopback address
and a fresh token in an owner-only `daemon.json`. Connection threads read only `self.bundle`, a frozen view of one
generation. One writer thread scans and indexes. It commits, brings the index up to date with the folder, reopens it
memory-mapped, writes its traces and history, and only then swaps in the next bundle. It alone replaces the bundle and
saves the files beside the index: what another thread wants recorded it asks the writer for, and waits until that is
done. PyMuPDF only ever runs on the thread of `self.pdf`.

While the folder is quiet the same thread enriches the generation being served: it re-reads all files for relationships
and scores pairs of passages in a short-lived child process. It gives way as soon as a file changes, and publishes what
it found only if that exact generation is still the latest. None of this can delay or fail an index update.

Images, sound, video and the pages of PDFs are read in the same way, one page or file at a time, by a child process of their
own. Only one such child runs at once, and the two kinds of work take turns. One more runs only while somebody waits to see a
part of a video. What was read of them is kept beside the index and never becomes a part of it, so a change of nothing but such
files makes no new generation: `media_rev` counts those.

A new index that is to use an ONNX model is first built with the hashing encoder, which takes seconds, and served. One
background thread then builds the ONNX index in memory from the very same files. The writer publishes it, if nothing it was
made from has changed: HASH_READY -> ENRICHING -> COMMITTING -> ONNX_READY. An edit throws it away and it is begun again.
"""
from __future__ import annotations

import array, collections, contextlib, copy, gc, hashlib, itertools, json, math, os, queue, re, socket, socketserver, subprocess, sys
import threading, time, traceback, uuid
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, BinaryIO, Callable, Collection, Iterable, Iterator, Mapping, NamedTuple, Sequence

import atlas  # its submodules load on first use, so `atlas status` and `atlas stop` never import NumPy
from . import _moonshine, _scope_open, media_obs, nli_worker
from ._mcp_wire import LoopbackServer, read_hello, serve_frames
from .media_obs import MediaCensus, MediaObservationStore, MediaSource
from .mcp_living import (LOCK_HELD_EXIT, MAX_TEXT_BYTES, LivingSession, Place, absolute_model_paths, connect_daemon,
                         daemon_options, ensure_daemon, modality_of, parse_place, read_descriptor, require_model)
from .mcp_orient import AtlasBackend, _NoEncoder
from .traces import (MAX_BUFFERED_SESSIONS, MAX_LOCATORS, MAX_VERIFIED_OPENS, ChangeJournal, Generation, MediaRef, TraceStore, _require,
                     _Sidecar, endpoint_key, make_ptr_id, video_at, video_moment)
from .worker_sup import WorkerResult, WorkerSupervisor

if TYPE_CHECKING:  # it loads NumPy: the functions that need it import it
    from .tensions import TensionStore, _Source

DRAIN_S, QUIET_EVERY_S, MIN_SIGNAL, UTC = 10.0, 3600.0, 1e-3, "%Y-%m-%dT%H:%M:%SZ"
MAX_INLINE_BYTES = 512 * 1024  # of changed files searched for relationships before they are published; about a second
FIRST_PREVIEW_BYTES = 256 * 1024  # of text files whose previews a first index waits for
MAP_PREVIEW_FILES, MAP_PREVIEW_BYTES = 3, 2_000_000  # ranked sources and their total bytes, for one search
MAP_PREVIEW_WAIT_S, MAP_PREVIEW_RAM = 2.0, 128 * 1024 * 1024
MAX_EXCERPTS, MAX_EXCERPT_BYTES = 512, 256 * 1024  # made for searches and kept; bytes of them and of what they are kept by
TRACE_WAIT_S, OPENED_WAIT_S = 30.0, 0.25  # for the writer to record a trace, and to note that a source was opened
MAX_DEFERRED = 2  # checks in a row that may put off reading every file because somebody waits for them
REST = 10  # after re-reading every file, leave that alone for this many times as long as it took
PREVIEW_CHARS, SCOPE_CHARS = 108, 48
NLI_ENV = "ATLAS_ENABLE_NLI"  # "1", and nothing else, switches the scoring of similar passages on
NLI_MODULE, MEDIA_MODULE = "atlas.nli_worker", "atlas.media_worker"
MAX_MEDIA_BYTES = 64 * 1024 * 1024  # of one image, sound or PDF: larger ones can be neither read nor shown. For a video see `_most_bytes`
INLINE_MEDIA_BYTES, QUIET_MEDIA_BYTES = 64 * 1024 * 1024, 512 * 1024 * 1024  # digested before the list of them is published
SIGN_S = 5.0  # for the drawings of a page that is shown before it was read
MEDIA_TRIES, MAX_PDF_SCANS = 2, 32  # for a page or file that gave no result; PDFs whose search for secrets is remembered
MEDIA_WAIT_S, MAX_MEDIA_WAIT_S = 60.0, 3600.0  # before a file that could not be opened `MEDIA_TRIES` times is tried again
BATCH_PAIRS, BATCH_CHARS, PASSAGE_BYTES = 16, 40_000, 4096  # one scoring job; the most sent of one passage
SCORE_TRIES = 3  # for a scoring job whose process fails
NEAR_BYTES = 8192  # on either side of what is opened of a Word file, read with it by the guard of the index
MAX_EXTRACTS, MAX_EXTRACT_BYTES, MAX_ONE_EXTRACT = 32, 8 * 1024 * 1024, 2 * 1024 * 1024  # opened documents kept as text
_CODE_SUFFIXES = {".py", ".js", ".jsx", ".mjs", ".cjs", ".ts", ".tsx", ".rs", ".kt", ".kts"}
MAX_JUDGE_REST_S = 600.0  # the longest rest before a file on which a guard failed is read again
MAX_SAMPLES = 5  # names of files that are too large, in the overview
WARM_ROOM = 256 * 1024 * 1024  # memory that must be free before the search model is loaded ahead of the first question
MEDIA_ROOM = 128 * 1024 * 1024
VIDEO_ROOM = 200_000_000  # the most that reading a part of a video may need, in whatever way; the process itself stops there
# What somebody waits for: the pictures of a part of a video, and a closer look at parts that a search found. The process that makes the
# pictures ends itself at `WORK_S`; the one that looks more closely ends when the search stops waiting for it.
SHOW_WAIT_S, MAX_CLEAN_TILES, MAX_CLOSER = 60.0, 512, 256
# Why a part of a video could not be measured, by an answer about exactly that part of exactly that file, that is a fault of what is
# in it. Only then is it ever left out. Any other reason says nothing about the file, and it is still due.
UNMEASURABLE = "failed", "memory_budget_exceeded", "visual_input_too_large"
SCORE_ROOM = 128 * 1024 * 1024
ENCODE_BATCH, ENCODE_ROOM = 16, 64 * 1024 * 1024  # texts handed to the encoder together; memory that must be free before each run
RETRY_ENCODING_S = 60.0, 3600.0  # after an ONNX index could not be built: the first wait, and the longest
MEMORY_RETRY_S = 5.0, 15.0, 60.0, 300.0  # after a 1st, 2nd, 3rd and every later failure in a row for want of memory
DIAG_FILE, MAX_DIAG_CHARS = "daemon_diag.json", 200
# All that is ever kept of the message of a failure for want of memory. Whatever else it says may be text of the folder.
_MEMORY_MESSAGE = re.compile(
    r"Unable to allocate [0-9.]{1,12} (?:bytes|[KMGTPE]iB)"
    r"(?: for an array with shape \([0-9, ]{1,80}\) and data type (?:bool|object|(?:u?int|float|complex)[0-9]{1,3})(?![A-Za-z0-9_]))?"
    r"|projected host RAM [0-9.]{1,12} GiB >= [0-9.]{1,12} GiB"
    r"|projected free host RAM -?[0-9]{1,9}(?:\.[0-9]{1,9})? GiB < [0-9.]{1,12} GiB reserve"
    r"|(?:std::)?bad[ _]alloc(?:ation)?(?![A-Za-z0-9_])|can't (?:start|allocate) (?:new thread|lock)|[Nn]ot enough memory|[Oo]ut of memory")
_NO_ROOM_TO_TELL = "memory error"  # said of a failure when there is no memory even for its message
MAX_SEEDS, MAX_SCORED, MIN_SIMILARITY, MIN_SCORE = 256, 64, 0.5, 0.5  # pairs looked for and scored per generation
MAX_STEP_DETAIL_ENTRIES = 32_768  # unit ids and derived-part tuples kept across unpublished steps


class Speech(NamedTuple):
    """Where a recording is to be transcribed from, and where the window before that begins, if it was read."""
    start_sample: int
    context_sample: int | None


class Slice(NamedTuple):
    """Where a video is to be measured from."""
    task_start_ms: int


class _Step(NamedTuple):
    """One committed generation on the way to the next publication; unit details are cleared once published."""
    generation: Generation
    census: Mapping[str, Any]
    active: Any
    units: Mapping[str, tuple[int, ...] | None] | None = None
    derived_parts: Mapping[str, frozenset[tuple[str, int, str]] | None] | None = None
    uid_epoch: int = 0


class Bundle(NamedTuple):
    """Everything an answer may read. Replaced whole, never changed in place."""
    pin: Any  # immutable engine state; ptr_ids index its `pointers`
    cursor: str
    traces: TraceStore
    journal: ChangeJournal
    coverage: Mapping[str, Any]
    modalities: Mapping[str, int]
    changed: frozenset
    backend: AtlasBackend
    bridge_backend: AtlasBackend | None  # None when the index is served by word search only
    generation: Generation | None = None  # the full identity behind `cursor`
    tensions: TensionStore | None = None  # relationships of exactly this generation; read them with `query_edges`
    previews: Mapping[int, str] = {}  # unit id -> the start of its redacted text; a unit not read yet has none
    scopes: Mapping[str, str] = {}  # source id -> its title, else its path
    encoder_mode: str = ""  # "onnx", "hash" or "lexical"
    encoder_reason: str = ""
    line_counts: Mapping[tuple[str, str], int] = {}  # (source id, file sha256) -> lines, counted when the file was read
    withheld: Mapping[str, frozenset] = {}  # Word file -> its paragraphs with a part of a credential; without one not judged yet
    media_census: MediaCensus | None = None  # images, sound, video and PDFs as they are now
    media_obs: MediaObservationStore | None = None  # what was read of exactly those: derived, and never to be trusted
    clean_units: frozenset[int] = frozenset()  # unit ids of `pin` in which, from end to end, no guard found anything
    nli_enabled: bool = False  # were scores of similar passages asked for; without it, saved ones are not told
    code_bytes: Mapping[str, tuple[str, bytes]] = {}  # certified, digest-bound raw code; disposable and never persisted
    deferred_previews: frozenset[str] = frozenset()  # raw sources a search may guard on demand, without saving them

    def line_count(self, source_id: str, file_sha256: str) -> int | None:
        return self.line_counts.get((source_id, file_sha256))


_TITLE = re.compile(r"^(?:#{1,6}[ \t]+|title:[ \t]*)([^\n]*\w[^\n]*)", re.I | re.M)
_FIRST_LINE = re.compile(r"^([^\n]*[^\W\d_]{3}[^\n]*)", re.M)


def _path_scope(source_id: str) -> str:
    return source_id if len(source_id) <= SCOPE_CHARS else "\u2026" + source_id[1 - SCOPE_CHARS:]


class PreviewTable(_Sidecar):
    """What `Bundle.previews` and `Bundle.scopes` are made from, saved so that a restart does not read every file again.
    `sources` maps a source to [file sha256, extractor spec, first unit id, title, one preview per unit, lines or None, of a
    Word file the locators in `Bundle.withheld`, else None, for each unit "1" if no guard found anything in all of it, else
    "0"]. Previews that another version of the guard let through, or that do not say this, are not used: their files are read
    again."""
    FILENAME, SCHEMA, _SAVED = "previews.v1.json", "atlas.previews.v4", ("sources", "preview_guard_version")

    def __init__(self, generation: Generation):
        from ._open_guard import GUARD_VERSION

        super().__init__(generation)
        self.sources: dict[str, list[Any]] = {}
        self.preview_guard_version = GUARD_VERSION

    def _restore(self, doc: Mapping[str, Any]) -> None:
        _require(doc.get("preview_guard_version") == self.preview_guard_version, "guard_mismatch")
        for sid, (sha, spec, first, title, texts, lines, withheld, clean) in doc["sources"].items():
            _require(all(isinstance(t, str) for t in (sha, spec, title, *texts)) and type(first) is int
                     and len(title) <= SCOPE_CHARS and all(len(t) <= PREVIEW_CHARS for t in texts)
                     and (lines is None or type(lines) is int and lines >= 0)
                     and type(clean) is str and len(clean) == len(texts) and set(clean) <= {"0", "1"}
                     and (type(withheld) is list and all(isinstance(at, str) for at in withheld)
                          if atlas.chunk.container_kind(sid) == "docx" else withheld is None), "damaged")
        super()._restore(doc)

    def save(self, index_dir: str | Path) -> None:
        kept = copy.copy(self)
        kept.sources = dict(self.sources)  # over the size cap the file loses some, memory does not
        super(PreviewTable, kept).save(index_dir)

    def _shed(self) -> None:
        for sid in list(self.sources)[:len(self.sources) // 8 + 1]:
            del self.sources[sid]


class _Parts:
    """Where every page, paragraph or block of rows is in the text of its document, in three numbers each: a Word file has one for every line, and
    as tuples they would need several times the memory of their text."""

    def __init__(self, parts: Iterable[tuple[str, int, int]]):
        self.kind, self.numbers, self.starts, self.ends = "", *(array.array("q") for _ in range(3))
        for locator, start, end in parts:
            self.kind, number = atlas.extract.locator_place(locator)
            for column, value in ((self.numbers, number), (self.starts, start), (self.ends, end)):
                column.append(value)

    def __len__(self) -> int:
        return len(self.numbers)

    def __getitem__(self, i: int) -> tuple[str, int, int]:
        return atlas.extract.locator_at(self.kind, self.numbers[i]), self.starts[i], self.ends[i]

    def find(self, locator: str) -> list[int]:
        """The places in this list of the parts of that name. There should be one."""
        try:
            kind, number = atlas.extract.locator_place(locator)
        except ValueError:
            return []
        return [i for i, n in enumerate(self.numbers) if n == number] if kind == self.kind else []


class _Extract(NamedTuple):
    """The verified text of one PDF, Word file or workbook: its parts joined as they were when it was searched for secrets."""
    joined: bytes
    parts: _Parts | tuple[()]
    secrets: tuple[tuple[int, int], ...]
    withheld: frozenset = frozenset()  # the parts of which nothing is given
    pages: int = 0  # of a PDF, also those without text
    sheets: tuple[Any, ...] = ()  # of a workbook, all its tabs; the name of one is None if it is protected

    @property
    def size(self) -> int:
        """Bytes it is counted as: its text, and about what Python needs for the rest."""
        return len(self.joined) + 24 * len(self.parts) + 120 * (len(self.secrets) + len(self.withheld)) + 600 * len(self.sheets)


class _Extracts:
    """The documents opened last, in memory only. The limits are on what is kept here, not on what the process uses. The
    threads that open documents share it, and what it returns is checked again each time: see `Daemon.derived_part`."""

    def __init__(self) -> None:
        self._kept: collections.OrderedDict[tuple[str, ...], _Extract] = collections.OrderedDict()
        self.size = 0
        self._lock = threading.Lock()

    def __len__(self) -> int:
        return len(self._kept)

    def get(self, key: tuple[str, ...]) -> _Extract | None:
        with self._lock:
            if (found := self._kept.get(key)) is not None:
                self._kept.move_to_end(key)
            return found

    def put(self, key: tuple[str, ...], extract: _Extract) -> None:
        with self._lock:
            if extract.size > MAX_ONE_EXTRACT or key in self._kept:
                return
            while self._kept and (len(self._kept) >= MAX_EXTRACTS or self.size + extract.size > MAX_EXTRACT_BYTES):
                self.size -= self._kept.popitem(last=False)[1].size
            self._kept[key], self.size = extract, self.size + extract.size

    def clear(self) -> None:
        with self._lock:
            self._kept.clear()
            self.size = 0


class _Excerpts:
    """The excerpts that searches asked for last, in memory only, each by all that it was made from: the cursor, the source and
    its digest, the passage and its digest, and the rules. Only `Daemon.keep_excerpts` adds any."""

    def __init__(self) -> None:
        self._kept: collections.OrderedDict[tuple[Any, ...], tuple[str, int]] = collections.OrderedDict()
        self.size = 0
        self._lock = threading.Lock()

    def __len__(self) -> int:
        return len(self._kept)

    def get(self, key: tuple[Any, ...]) -> str | None:
        with self._lock:
            if (found := self._kept.get(key)) is None:
                return None
            self._kept.move_to_end(key)
            return found[0]

    def put(self, key: tuple[Any, ...], excerpt: str) -> None:
        size = len(repr(key).encode()) + len(excerpt.encode())
        with self._lock:
            if size > MAX_EXCERPT_BYTES or key in self._kept:
                return
            while self._kept and (len(self._kept) >= MAX_EXCERPTS or self.size + size > MAX_EXCERPT_BYTES):
                self.size -= self._kept.popitem(last=False)[1][1]
            self._kept[key], self.size = (excerpt, size), self.size + size

    def forget(self, source_id: str) -> None:
        """Let go of what was made from a file that is not what it was."""
        with self._lock:
            for key in [key for key in self._kept if key[1] == source_id]:
                self.size -= self._kept.pop(key)[1]

    def clear(self) -> None:
        with self._lock:
            self._kept.clear()
            self.size = 0


class _Encoding:
    """One attempt to build the ONNX index of a generation. The writer thread starts it, may cancel it, and takes its result;
    its own thread only fills in `done`, then `result` or `error`, then `over`."""

    def __init__(self, seen: Bundle, census: Mapping[str, Any], policy: bool, target: Any, manifest_stat: Any):
        self.generation, self.census, self.policy, self.target = seen.generation, census, policy, target
        self.manifest_stat, self.token = manifest_stat, f"sha256:{seen.generation.manifest_sha256}"
        self.encoder_id, self.total, self.done = "", len(seen.pin.active_ids), 0
        self.cancelled, self.over = threading.Event(), threading.Event()
        self.result: tuple[Any, Any] | None = None  # the index, not saved yet, and the encoder that is to serve it
        self.error: Exception | None = None
        self.thread: threading.Thread | None = None


class _Interruptible:
    """An encoder that asks `check` before every single run of the model whether to go on. Texts of like length are encoded
    together. What it makes is what the encoder inside makes, so it has the same identity and vectors can be reused alike."""

    def __init__(self, encoder: Any, check: Callable[[], None], encoded: Callable[[int], None]):
        self._encoder, self._check, self._encoded = encoder, check, encoded

    @property
    def dim(self) -> int:
        return self._encoder.dim

    @property
    def model_id(self) -> str:
        return self._encoder.model_id

    @property
    def reuse_fingerprint(self) -> str | None:
        return getattr(self._encoder, "reuse_fingerprint", None)

    def encode_units(self, texts: Any, *, max_subspans: int) -> tuple[Any, list[Any]]:
        import numpy as np

        if max_subspans != 1:
            raise ValueError("only whole passages are encoded here")
        order, rows = sorted(range(len(texts)), key=lambda i: -len(texts[i])), np.empty((len(texts), self.dim), np.float32)
        for start in range(0, len(order), ENCODE_BATCH):
            batch = order[start:start + ENCODE_BATCH]
            self._check()
            rows[batch] = self._encoder.encode_texts([texts[i] for i in batch], on_batch=lambda _done, _total: self._check())
            self._encoded(len(batch))
        return rows, [rows[i:i + 1] for i in range(len(texts))]


def _most_bytes(source_id: str) -> int:
    """How large a media file may be to be listed. Only a video may be larger than the others, for it is never held whole."""
    from .visual_open import MAX_VIDEO_BYTES

    return MAX_VIDEO_BYTES if media_obs.media_modality(source_id) == "video" else MAX_MEDIA_BYTES


def _open_without_blocking(path: Path) -> BinaryIO:
    """Open a file that somebody may delete or rename meanwhile, or whose folder they may remove. On Windows an ordinary
    open makes that fail. (Renaming another file over an open one fails there however it was opened.)"""
    if os.name != "nt":
        return atlas.chunk._open_handle_bound(path)[0]
    import ctypes, msvcrt

    c = atlas.chunk
    k32 = c._kernel32()
    handle = k32.CreateFileW(str(path), 0x80000000, c._FILE_SHARE_ALL, None, c._OPEN_EXISTING, 0, None)  # to read
    if handle is None or handle == ctypes.c_void_p(-1).value:
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        fd = msvcrt.open_osfhandle(handle, os.O_RDONLY | os.O_BINARY)  # from here on the descriptor owns the handle
    except BaseException:
        k32.CloseHandle(handle)
        raise
    try:
        return os.fdopen(fd, "rb")
    except BaseException:
        os.close(fd)
        raise


class _Files(collections.abc.Mapping):
    """The indexed files, each read when it is asked for. A read is refused once the daemon has something better to do.
    What was read may differ from what was indexed: every user compares the digest."""

    def __init__(self, daemon: "Daemon", names: Iterable[str]):
        self.daemon, self.names = daemon, dict.fromkeys(names)

    def __getitem__(self, sid: str) -> bytes:
        self.daemon._give_way()
        c = atlas.chunk
        cap = MAX_TEXT_BYTES if c.container_kind(sid) is None else c._MAX_CONTAINER_BYTES
        path, custody = self.daemon.root / sid, (self.daemon.root, (self.daemon.index,))
        with _open_without_blocking(path) as stream:
            c._verify_scanned_handle(c._canonical_handle_path(stream.fileno()), path, *custody)
            raw = stream.read(cap + 1)
            c._verify_scanned_handle(c._canonical_handle_path(stream.fileno()), path, *custody)
        if len(raw) > cap:
            raise KeyError(sid)
        return raw

    def __iter__(self) -> Iterator[str]:
        return iter(self.names)

    def __len__(self) -> int:
        return len(self.names)


def _extract(sid: str, raw: bytes) -> Any:
    """The text of a PDF, Word file or workbook, part by part, naming the file it was made from."""
    return atlas.extract.container_reader(atlas.chunk.container_kind(sid))[1](raw)


class _Texts(_Files):
    """The text of the PDF files, Word files and workbooks among the indexed files, each read and extracted when it is asked for."""

    def __init__(self, daemon: "Daemon", names: Iterable[str]):
        super().__init__(daemon, (s for s in names if atlas.chunk.container_kind(s)))

    def __getitem__(self, sid: str) -> Any:
        return _extract(sid, super().__getitem__(sid))


def _active(census: Mapping[str, Mapping[str, Any]]) -> dict[str, str]:
    return {s: e["content_sha256"] for s, e in census.items() if len(e["content_sha256"]) == 64}


def _identities(census: Mapping[str, Mapping[str, Any]]) -> dict[str, tuple]:
    """What each source was read as: its bytes, and what made text of them."""
    return {s: tuple(e.get(k) for k in ("content_sha256", "byte_len", "kind", "extractor_spec_sha256")) for s, e in census.items()}


def _changed(before: Mapping[str, Any], after: Mapping[str, Any]) -> tuple[set[str], set[str]]:
    """`(added or replaced, removed)` sources between two censuses."""
    identity = lambda e: (e["content_sha256"], e.get("extractor_spec_sha256"), e["occurrence_id"])
    return ({s for s, e in after.items() if s not in before or identity(before[s]) != identity(e)}, before.keys() - after.keys())


def _similar_pairs(pin: Any, latest: Iterable[str], scored: Iterable[tuple[int, int]], below: int | None,
                   ) -> tuple[list[tuple[int, int]], tuple[tuple[int, int] | None, int | None]]:
    """Up to `MAX_SCORED` pairs of unit ids that are worth scoring: similar passages of different prose files (text, PDF or
    Word; the rows of a workbook are none), none of them in `scored`. Each of up to `MAX_SEEDS` passages gives its nearest one. Pairs that touch a source in
    `latest` lead, then the most similar.

    A quarter of the seeds is for the other, older passages, so that no stream of edits keeps them waiting for good; seeds
    that either kind does not need go to the other. Older passages take turns from the highest unit id down, starting `below`
    the last one and going on from the top, so that passages added meanwhile never go before those that already wait. The first
    of them that has a pair with another older passage gets the second place in the queue. That pair is returned too, or None,
    with the id of the last passage that had its turn: the next `below`, once the pair is done with.

    The pin's own scores rank the pairs. They are relative to the corpus mean, which sets all passages of a small folder
    apart, so whether two passages are close at all is judged by their vectors as encoded."""
    import numpy as np

    names, latest, raw = pin._src_names, set(latest), pin._generation._X
    prose = np.array([modality_of(s) in ("text", "pdf") and atlas.chunk.container_kind(s) != "xlsx" for s in names] or [False])
    at = np.flatnonzero(prose[pin._pos_src_idx] & pin._pos_safe_mask) if len(pin._pos_src_idx) else np.empty(0, int)
    ids = pin.active_ids[at]
    source, text = pin._pos_src_idx[at], pin.p_sha[ids]
    fresh = np.array([s in latest for s in names] or [False])[source] if at.size else at.astype(bool)
    new, old = np.flatnonzero(fresh), np.flatnonzero(~fresh)
    old = old[np.argsort(ids[old])[::-1]]
    if below is not None:
        old = np.concatenate([old[ids[old] < below], old[ids[old] >= below]])
    room = max(MAX_SEEDS - MAX_SEEDS // 4, MAX_SEEDS - len(old))
    seeds = [*new[:room], *old[:MAX_SEEDS - min(room, len(new))]]
    known: dict[int, set[int]] = {}  # unit -> those it was scored with
    for a, b in scored:
        known.setdefault(a, set()).add(b)
        known.setdefault(b, set()).add(a)

    def nearest(i: int, scores: Any) -> tuple[tuple[int, int], int] | None:
        """The pair of `i` with the highest of `scores`, and the place of the other passage, if the two are close."""
        j = int(np.argmax(scores))
        pair = tuple(sorted((int(ids[i]), int(ids[j]))))
        a, b = (raw[u].astype(np.float64) for u in pair)
        close = scores[j] > -1.0 and a @ b >= MIN_SIMILARITY * np.linalg.norm(a) * np.linalg.norm(b) > 0
        return (pair, j) if close else None

    found: dict[tuple[int, int], tuple[bool, float]] = {}
    waiting = None
    for i in seeds:
        scores = np.where((source == source[i]) | (text == text[i]), -1.0, pin.score_dense(pin.z_matrix[at[i]], pos_ids=at))
        met = known.get(int(ids[i]), set())
        if (best := nearest(i, scores)) and int(ids[best[1]]) not in met:
            found[best[0]] = not (fresh[i] or fresh[best[1]]), -float(scores[best[1]])
        if not fresh[i] and waiting is None:
            below = int(ids[i])
            if best := nearest(i, np.where(fresh | np.isin(ids, list(met)), -1.0, scores)):
                waiting = best[0]
    ranked = sorted(found, key=lambda pair: (found[pair], pair))
    first = [pair for pair in ranked[:1] if not found[pair][0]]
    queue = dict.fromkeys([*first, *([waiting] if waiting else ()), *ranked])
    return list(queue)[:MAX_SCORED], (waiting, below)


def _passage(source: _Source, p: Any) -> tuple[dict[str, Any], str] | None:
    """One unit as an end of an edge, and its exact text to score. None when it touches a secret, or when the extracted
    text is not the one that was indexed."""
    if atlas.snapshot.is_derived_pointer(p):
        if (base := next((a for a, _, locator in source.segments if locator == p.locator), None)) is None:
            return None
        start, end = base + p.utf8_start, base + p.utf8_end
        if hashlib.sha256(source.data[start:end]).hexdigest() != p.derived_span_sha256:
            return None
    else:
        start, end = p.byte_start, p.byte_end
    if end - start > PASSAGE_BYTES:
        cut = source.data.rfind(b" ", start, start + PASSAGE_BYTES)
        end = cut if cut > start else start + PASSAGE_BYTES
        while end > start and source.data[end] & 0xC0 == 0x80:  # never half a character
            end -= 1
    text = source.data[start:end].decode("utf-8")
    witness = source.witness(start, end) if text.strip() else None
    return witness and (witness, text)


def _statement(end: Mapping[str, Any], text: str, span: Iterable[int]) -> dict[str, Any]:
    """The characters `span` of a passage as an end of their own. No part of the passage is secret, so neither are they."""
    first, last = span
    quote = text[first:last]
    first = len(text[:first].encode())
    last, digest = first + len(quote.encode()), hashlib.sha256(quote.encode()).hexdigest()
    if part := end.get("derived"):
        return {**end, "quote": quote, "derived": {**part, "utf8_start": part["utf8_start"] + first,
                                                   "utf8_end": part["utf8_start"] + last, "derived_span_sha256": digest}}
    return {**end, "quote": quote, "span": [end["span"][0] + first, end["span"][0] + last], "digest": digest}


def _own_copy(store: MediaObservationStore) -> MediaObservationStore:
    """A copy that can be changed while others read `store`. Records are never changed in place, so they are shared."""
    new = copy.copy(store)
    new.observations = dict(store.observations)
    new.page_progress = {sid: [*entry[:2], list(entry[2])] for sid, entry in store.page_progress.items()}
    new.transcript_progress = dict(store.transcript_progress)  # its entries are replaced, never changed
    new.video_temporal_progress = dict(store.video_temporal_progress)  # so are these
    new.source_index = {sid: set(ids) for sid, ids in store.source_index.items()}
    new.page_sig_hints = {sid: dict(sigs) for sid, sigs in store.page_sig_hints.items()}
    new.pixel_verdicts = {sid: [*entry[:2], dict(entry[2])] for sid, entry in store.pixel_verdicts.items()}
    return new


def _rule_notices(skipped: Collection[tuple[str, int]]) -> list[str]:
    """What to say of the `.gitignore` lines that were left out, given as `(source id, line)`."""
    lines = tuple(skipped)  # a look that is under way may add to them
    named = [f"{s} line {n}" for s, n in lines if not atlas.snapshot.is_withheld_path(s)][:MAX_SAMPLES]
    return [f"{len(lines)} .gitignore line(s) with a NUL byte skipped; all other rules apply. Fix or "
            f"remove: {', '.join(named) or 'withheld'}"] if lines else []


def _was_read(record: Mapping[str, Any]) -> bool:
    return record["modality"] == "audio_activity" or record["metadata"].get("ocr_status") in ("ok", "partial")


def _write_private(path: Path, doc: Mapping[str, Any]) -> None:
    """Atomically publish `doc` in a file only the current account can open, or raise before writing any of it."""
    tmp = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        with os.fdopen(os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "wb", buffering=0) as fh:
            if os.name == "nt":
                run = lambda tool, *args: subprocess.run(
                    [str(Path(os.environ["SystemRoot"], "System32", tool)), *args], capture_output=True, text=True,
                    check=True, timeout=30, stdin=subprocess.DEVNULL, creationflags=subprocess.CREATE_NO_WINDOW).stdout
                sid = run("whoami.exe", "/user", "/fo", "csv", "/nh").strip().rsplit(",", 1)[-1].strip('"')
                run("icacls.exe", str(tmp), "/inheritance:r", "/grant:r", f"*{sid}:(R,W,D)")  # D: it can be replaced
            elif os.fstat(fh.fileno()).st_mode & 0o077:
                raise PermissionError("this filesystem cannot make the daemon's token private")
            fh.write(json.dumps(doc).encode())
            os.fsync(fh.fileno())
        atlas.snapshot._replace_with_retry(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def _memory_message(exc: MemoryError) -> str:
    """The part of the first line of its message that only tells of memory, or "": never a traceback, a path or text of a file.
    Never raises: a writer that failed for want of memory has to live on when this wants some too."""
    try:
        known = _MEMORY_MESSAGE.search(f"{exc}"[:4000].partition("\n")[0])
        return atlas.chunk.redact_source_bytes_v3(known[0].encode())[0].decode()[:MAX_DIAG_CHARS] if known else ""
    except Exception:  # noqa: BLE001
        return _NO_ROOM_TO_TELL


def _told(exc: BaseException) -> str:
    """What a status says of a failure: its message where that is about the machine, else only its kind. Never raises."""
    try:
        message = _memory_message(exc) if isinstance(exc, MemoryError) else f"{exc}" if isinstance(exc, (OSError, RuntimeError)) else ""
        return message[:200] or type(exc).__name__
    except MemoryError:
        return _NO_ROOM_TO_TELL


def _print_failure(exc: BaseException) -> None:
    """The traceback of a failure, if there is memory for one."""
    try:
        traceback.print_exception(exc)
    except Exception:  # noqa: BLE001
        pass


def _own_rss() -> int | None:
    """The physical memory this process uses now, where the system says so without a further package."""
    return atlas.ram_guard.process_rss_bytes()


class _MemoryRest:
    """How long one kind of work rests after it failed for want of memory: ever longer, until it succeeds."""

    def __init__(self) -> None:
        self.failures, self.until = 0, 0.0

    def failed(self) -> None:
        self.until = time.monotonic() + MEMORY_RETRY_S[min(self.failures, len(MEMORY_RETRY_S) - 1)]
        self.failures += 1

    def succeeded(self) -> None:
        self.failures, self.until = 0, 0.0


class _Wake(threading.Event):
    """Set to have the folder checked now. That also ends the writer's wait for something to do."""

    def __init__(self, requests: queue.SimpleQueue):
        super().__init__()
        self._requests = requests

    def set(self) -> None:
        super().set()
        self._requests.put(None)


class _Waiter:
    """Somebody who waits, until `deadline` on the monotonic clock, for a check of the folder that begins after they asked."""

    def __init__(self, deadline: float = float("inf")) -> None:
        self.deadline = deadline
        self.over, self.bundle, self.why = threading.Event(), None, "timeout"  # `why` there is no bundle


class _Admission:
    """Counts the requests being answered. Once closed it refuses new ones, also on connections that are already open."""

    def __init__(self) -> None:
        self._changed, self._open, self._closed = threading.Condition(), 0, False

    def __enter__(self) -> None:
        with self._changed:
            if self._closed:
                raise ConnectionAbortedError("the daemon is stopping")
            self._open += 1

    def __exit__(self, *_exc: Any) -> None:
        with self._changed:
            self._open -= 1
            self._changed.notify_all()

    def close(self) -> None:
        with self._changed:
            self._closed = True

    def drained(self, timeout: float) -> bool:
        with self._changed:
            return self._changed.wait_for(lambda: not self._open, timeout)


class _Handler(socketserver.BaseRequestHandler):
    def handle(self) -> None:
        daemon, conn = self.server.owner, self.request
        hello = read_hello(conn, daemon.token.encode()) or {}
        verdict, may_stop = {}, hello.get("op") == "stop"
        if hello.get("op") == "stop_if":  # an operation of its own: a daemon that does not know it does nothing
            pid, instance = hello.get("expected_pid"), hello.get("expected_instance_id")
            may_stop = type(pid) is int and pid == os.getpid() and type(instance) is str and instance == daemon.instance_id
            verdict = {"stop_if": "accepted"} if may_stop else {"stop_if": "refused", "error": "identity_mismatch"}
        if hello:
            daemon.ready.wait(1.0 if hello.get("op") == "status" else 0.0)  # a small folder is indexed by then
            conn.sendall(json.dumps({"auth": "ok", "instance_id": daemon.instance_id, "corpus_root": str(daemon.root),
                                     "index_dir": str(daemon.index), "status": daemon.status(), **verdict}).encode() + b"\n")
        if may_stop:
            daemon.stop()
        elif hello.get("op") == "mcp":
            conn.settimeout(None)
            daemon.clients.add(conn)
            try:
                with contextlib.suppress(ConnectionAbortedError):
                    serve_frames(conn, LivingSession(daemon, uuid.uuid4().hex), daemon.gate)
            finally:
                daemon.clients.discard(conn)


class Daemon:
    ENCODE_START_DELAY_S = 2.0  # after the first bundle is served: the first search and open do not share the processor
    FG_GRACE_S = 0.0  # in-flight foreground requests preempt directly; nonzero trailing grace can starve polling callers
    FG_HOLD_S = 10.0  # the longest that one round of quiet work stands aside for calls, however they follow each other

    def __init__(self, place: Place, options: Mapping[str, Any]):
        (self.root, self.index), self.options = place, options
        self.poll_s, self.reconcile_every = options["poll_s"], options["reconcile_every"]
        asked = options.get("nli")
        self.nli_enabled = os.environ.get(NLI_ENV) == "1" if asked is None else bool(asked)  # decided once, and not saved
        self.token, self.instance_id = os.urandom(32).hex(), str(uuid.uuid4())
        self.fence, self.gate, self.clients = threading.RLock(), _Admission(), set()
        self.map_preview_slot = threading.Lock()  # a short mutex around checking and starting the one preview worker
        self._map_preview_thread: threading.Thread | None = None
        self.ready, self.stopping = threading.Event(), threading.Event()
        # What other threads want recorded, in order: (what to do, the future of its result). None only ends a wait.
        self.requests: queue.SimpleQueue = queue.SimpleQueue()
        self.wake, self.desk, self.accepting = _Wake(self.requests), threading.Lock(), False
        self.writer: int | None = None  # the thread that indexes
        # Those who wait for a check of the folder: for the next one, and for the one under way. `refusal.reason` tells the
        # thread that asked why it got nothing.
        self.refreshing, self.refusal = threading.Lock(), threading.local()
        self.pending: list[_Waiter] = []
        self.captured: list[_Waiter] = []
        self.pdf: Any = None  # the one PyMuPDF thread and those that open workbooks, while `run` is running
        self.bundle: Bundle | None = None
        # Session -> `endpoint_key` of all it opened in this generation, oldest first: what it may confirm. Changed under the fence.
        self.opens: dict[str, dict[tuple[Any, ...], None]] = {}
        self._traces_dirty = False  # are records served that could not be saved; the next publication or the end tries again
        self.steps: list[_Step] = []  # the published generation, then every one since
        self.mapped, self.built = True, False  # does the index serve from its files; was it first built by this process
        self.atlas = self.encoder = self.manifest_stat = self.last_quiet = None
        self.policy, self.read_only, self.notices, self.sidecars = True, False, [], {}
        self.extracts, self.excerpts = _Extracts(), _Excerpts()
        self.line_counts: dict[tuple[str, str], int] = {}  # of the files being served, and of those read since
        self.skipped: dict[str, Any] = {}  # what the last look at the folder left out
        self.ignore_notices: list[str] = []  # the ignore rules it could not read
        self.skipped_rules: list[tuple[str, int]] = []  # the same as `(source id, line)`, already while it looks
        self.state, self.detail, self.last_sync, self.last_tick = "starting", "", "", 0.0
        self.stats: dict[str, tuple[int, int]] = {}  # source_id -> (mtime_ns, size) when last read
        self.retry: set[str] = set()  # sources to read again whatever their stat says
        self.encoder_mode, self.encoder_reason, self.looked = "", "the index has not been opened yet", 0.0
        # Read while indexing and used by the next bundle, so that no file is read twice.
        self.fresh: dict[str, tuple] = {}  # source_id -> (file sha256, title, [(span sha256, preview) per unit], withheld, clean)
        self.docs: dict[str, bytes] | None = {}  # changed files to search for relationships; None: too many, do it later
        self.texts: dict[str, Any] = {}  # the extracted text of the PDF and Word files among them
        self.search: tuple[ThreadPoolExecutor, Future] | None = None  # its thread tries a local model during a first build
        self.first_bytes = 0  # of the text files read for a first index
        self.room = MAX_INLINE_BYTES  # how much more of both may be held
        self.staging: bytes | None = None  # the file the engine is reading now, and its text if it is a PDF
        self.staged: tuple | None = None  # (the extractor, its result)
        # Enrichment of the generation being served. Only the writer thread touches these.
        self.table: PreviewTable | None = None
        self.unread: list[str] = []  # indexed sources whose previews are missing
        self.guard_rest, self.guard_after = 0.0, 0.0  # before workbooks are staged again on which the guard failed, and until when
        self.code_bytes: collections.OrderedDict[str, tuple[str, bytes]] = collections.OrderedDict()
        self.code_wanted: list[str] = []  # cold-start candidates, at most sixteen, refilled only by the writer
        self.backfilled: Generation | None = None
        self.lexicon_kept: Generation | None = None  # the one whose word index was last looked at for the cache of it
        self.unjudged: set[str] = set()  # those of `unread` on which a guard failed: they are read again, after ever longer rests
        self.judge_after, self.judge_rest = 0.0, 0.0
        self.rest_until = 0.0
        self.pairs: tuple[Generation | None, list] = None, []  # the generation, and its pairs still to score
        self.scored: set[tuple[int, int]] = set()  # an edited file gets new unit ids, so its pairs are new
        self.latest: frozenset[str] = frozenset()  # the sources that the last publication added or changed
        self.below: int | None = None  # the older passage whose turn to be scored ended last; those with lower ids follow
        self.turn: tuple[tuple[int, int] | None, int | None] = None, None  # the pair whose turn it is, and `below` after it
        self.score_fails = 0  # how often in a row the scoring process failed
        self.asked = 0  # how many sources were waiting to be read again when quiet work began
        self.job: tuple | None = None  # (its future, what it was given to vouch for, edge id -> (pair, its two ends))
        self.media_job: tuple | None = None  # (its future, what it was given to vouch for, the source, its page, None, `Speech` or `Slice`)
        self.spoke = False  # did the last media job transcribe; then others go first, so that neither waits for all of the other
        # Did the last one that read no speech measure a video, and the last one that did, listen to one. Then what is not of a video goes first.
        self.sliced, self.spoke_video = False, False
        self.shards_due = True  # may there be files of measurements that nothing refers to, or references to files that are gone
        self.media_turn = False  # does the next free slot go to media; decided by what ran last
        self.media_due = True  # may the published list of media files differ from what is known of them
        # source -> (how often in a row it could not be opened, or its model not used; when to try again; why). Not saved.
        self.media_waits: dict[MediaSource, tuple[int, float, str]] = {}
        # source_id -> ((mtime_ns, size), sha256 or "" if it could not be read), the one digested last at the end
        self.media_seen: dict[str, tuple] = {}
        self.media_again: set[str] = set()  # those to digest again though they look the same
        self.media_rest, self.media_owed = 0.0, False  # when all of them may next be, and whether they are to be
        self.media_tries: collections.Counter = collections.Counter()  # (source, page or `Speech`) -> how often it gave no result
        self.page_sigs: dict[MediaSource, list[str]] = {}  # PDF -> the signatures of all its pages
        self.pdf_scans: collections.OrderedDict[str, tuple] = collections.OrderedDict()  # only the PDF thread touches it
        self._worker_sup = WorkerSupervisor()
        # The one process that reads a video for somebody who waits. It has a place of its own, for what is read in quiet time may take a
        # minute. It writes nothing.
        self._show_sup = WorkerSupervisor()
        self._show_lock = threading.Lock()  # for the next two
        # (source, digest of a tile as it was served) -> the text on it, once it was found clean; (source, start_ms, end_ms, how it was
        # measured, the files it was measured in, region) -> what a closer look found. Either can be found again: the oldest go.
        self.clean_tiles: collections.OrderedDict[tuple[Any, ...], str] = collections.OrderedDict()
        self.closer: collections.OrderedDict[tuple[Any, ...], dict[str, Any]] = collections.OrderedDict()
        # Every secret that was seen in a video since the start: (source_id, occurrence_id, raw_sha256, digest of a tile), and by the first three
        # the milliseconds of its pictures. Nothing is ever taken out, whether or not it could be written down. Only with the fence held.
        self.secret_tiles: set[tuple[Any, ...]] = set()
        self.secret_moments: dict[tuple[Any, ...], set[int]] = {}
        self.shards_bad: set[str] = set()  # videos of which a reader found a file of measurements that is not what it should be
        self._shards_lock = threading.Lock()  # for it and `shards_due`: a reader may find one while the writer looks after the others
        # The ONNX index that is to replace the one being served, which was built to answer sooner.
        self.chosen: dict[str, Any] = {}  # the content of living.v1.json
        self.target: Any = None  # the encoder it is to have; None when there is nothing to replace
        self.encoding: _Encoding | None = None
        self.replacement: Generation | None = None  # the generation that it became
        self.encode_after, self.encode_wait, self.encode_note = 0.0, RETRY_ENCODING_S[0], ""
        self.writer_memory, self.encoding_memory = _MemoryRest(), _MemoryRest()
        self.warm_due = False  # is the model of an index that was opened again still to be loaded before anyone asks
        self.warming: threading.Thread | None = None  # what loads it
        self.final_flush_done, self.final_flush_error = False, ""
        self._scheduler = threading.Condition()
        self._fg_active, self._last_fg_done = 0, float("-inf")
        self._stood_aside_s = 0.0  # how long this round of quiet work has: only the writer counts it, no call begins it anew
        self._fg_held_back = False  # was background work not begun because of a foreground call
        self._encode_paused, self._bg_worker_wanted = False, False
        self._bg_worker_reserved, self._bg_worker_woke, self._bg_unreaped = False, False, False
        self._encode_turn_seq, self._last_worker_encode_seq = 0, -1
        self._timing_stages: set[str] = set()

    @contextlib.contextmanager
    def foreground_request(self):
        """Track one foreground call. When the last one finishes, what was not begun because of them is looked at again."""
        with self._scheduler:
            self._fg_active += 1
            self._scheduler.notify_all()
        try:
            yield
        finally:
            with self._scheduler:
                self._fg_active -= 1
                self._last_fg_done = time.monotonic()
                if not self._fg_active:
                    self._scheduler.notify_all()
                    if self._fg_held_back:
                        self._fg_held_back = False
                        self.wake.set()

    def _holds_back(self) -> bool:
        """`_foreground_busy`, for work that is then not begun. Called under `_scheduler`: the end of the call is not missed."""
        self._fg_held_back = busy = self._foreground_busy()
        return busy

    def _foreground_busy(self) -> bool:
        return self._fg_active > 0 or time.monotonic() - self._last_fg_done < self.FG_GRACE_S

    def _timing_once(self, stage: str, **extra: Any) -> None:
        if not atlas.ram_guard.timing_enabled():
            return
        with self._scheduler:
            if stage in self._timing_stages:
                return
            self._timing_stages.add(stage)
        atlas.ram_guard.timing_event(stage, **extra)

    def _tree_rss(self) -> dict[str, int] | None:
        return atlas.ram_guard.process_tree_rss_bytes(extra_pids=self._worker_pids())

    def _worker_pids(self) -> tuple[int, ...]:
        """The processes that work for this one now."""
        supervisors = (getattr(self, name, None) for name in ("_worker_sup", "_show_sup"))
        return tuple(pid for one in supervisors if one is not None and (pid := one.active_worker_pid()) is not None)

    def _showing(self) -> bool:
        """Whether a video is being read for somebody who waits. Work that can wait does not begin meanwhile. Ask with `_scheduler` held:
        it is held from when such reading is admitted until it has begun."""
        return (one := getattr(self, "_show_sup", None)) is not None and one.is_slot_occupied()

    def _unseen_room(self) -> int:
        """Memory that was promised to work which began already, but does not show yet in what this process and its workers hold."""
        promised = WARM_ROOM if self._is_warming() else 0
        if self._bg_worker_reserved or self._worker_sup.is_slot_occupied():
            pid = self._worker_sup.active_worker_pid()
            promised += max(0, max(VIDEO_ROOM, MEDIA_ROOM, SCORE_ROOM) - (atlas.ram_guard.process_rss_bytes(pid) or 0 if pid else 0))
        return promised

    def has_saved_index(self) -> bool:
        """Whether an index already exists in memory or on disk, so startup only has to check it against the folder."""
        with contextlib.suppress(OSError):
            return self.atlas is not None or (self.index / "manifest.json").is_file()
        return self.atlas is not None

    def current_bundle(self, wait_s: float) -> Bundle | None:
        """The generation to answer from. None while an index that was just opened, or that another process just
        replaced, has still to be checked against the folder."""
        ready = self.ready.wait(wait_s)
        if time.monotonic() - self.last_tick > self.poll_s:  # an agent is active again: check now, not in a minute
            self.wake.set()
        return self.bundle if ready else None

    def watch_state(self) -> dict[str, Any]:
        state, detail, job, served = self.state, self.detail, self.encoding, self.bundle
        if state == "watching" and served is not None and served.encoder_mode == "hash":  # else the ONNX index is served already
            if job is not None:
                state, detail = "enriching", f"ready (lexical); encoding ONNX {job.done}/{job.total} units"
            elif self.target is not None:  # between two attempts, or about to begin
                state, detail = "enriching", self.encode_note or "ready (lexical); the ONNX index comes next"
        return {"state": state, "last_sync_utc": self.last_sync, **({"detail": detail} if detail else {})}

    def status(self) -> dict[str, Any]:
        b = self.bundle
        if b:
            shown = {"gen_cursor": b.cursor, "files": sum(b.modalities.values()), "coverage_gaps": b.coverage}
        else:  # a first index can take long: what is known to be left out is told at once
            gaps = {**self.skipped, "notices": self.notices + _rule_notices(self.skipped_rules)}
            shown = {"coverage_gaps": told} if (told := {name: v for name, v in gaps.items() if v}) else {}
        return {"pid": os.getpid(), "watch_state": self.watch_state(), "sidecars": self.sidecars,
                "encoder": {"mode": self.encoder_mode, "reason": self.encoder_reason}, **shown}

    def readiness_status(self) -> dict[str, Any]:
        """Whether a question can be answered now and, if not, how far indexing is. Never waits."""
        ready = self.ready.is_set() and self.bundle is not None
        return {"ready": ready, "status": self.state, "indexing": self.state in ("starting", "indexing", "syncing"),
                "progress": self.detail, "encoder_mode": self.encoder_mode, "encoder_reason": self.encoder_reason}

    def suspect(self, source_id: str) -> None:  # a tool saw this source differ from the index: read it again now
        self.retry.add(source_id)
        self._cancel_encoding()
        self.wake.set()

    def stop(self) -> None:
        for event in (self.stopping, self.ready, self.wake):
            event.set()
        with self._scheduler:
            self._scheduler.notify_all()
        self._settle("stopping")

    # --- a check of the folder that somebody waits for ---

    def refresh_now(self, timeout_s: float = 2.0) -> Bundle | None:
        """What is served after a check of the folder that began after this call. The writer makes it, as any other, and one
        check is enough for all who asked before it. None if it was not over in time, was not complete or could not be made:
        then nobody knows what changed, and `refusal.reason` says why. Giving up ends nothing that is under way."""
        waiter = _Waiter(time.monotonic() + timeout_s)
        with self.refreshing:
            if self.stopping.is_set():
                waiter.why = "stopping"
            elif not self.accepting or threading.get_ident() == self.writer:  # nobody would answer
                waiter.why = "unavailable"
            elif self.read_only:
                waiter.why = "read_only"
            else:
                self.pending.append(waiter)
            waits = waiter in self.pending
        if waits:
            self.wake.set()
            waiter.over.wait(max(0.0, waiter.deadline - time.monotonic()))
            with self.refreshing:  # an answer given in time counts, however late this thread wakes up; `_settle` gives no other
                waiter.over.set()  # from here on nobody waits
                if waiter in self.pending:
                    self.pending.remove(waiter)
                if self.stopping.is_set():
                    waiter.bundle, waiter.why = None, "stopping"
        self.refusal.reason = waiter.why
        return waiter.bundle

    def _settle(self, why: str = "") -> None:
        """Answer those whose check is over, with the bundle or with `why` there is none. They go on waiting if what was missing
        is looked at again at once. No bundle is given after a waiter's deadline or once the daemon stops, whatever the check
        found, and then nobody goes on waiting."""
        with self.refreshing:
            if self.stopping.is_set():  # it may have been told to stop while the check was under way
                why = "stopping"
            again = why in ("incomplete_scan", "not_published") and self.wake.is_set()
            waiters, self.captured = self.captured, []
            if why == "stopping":
                waiters, self.pending = waiters + self.pending, []
            for waiter in waiters:
                if waiter.over.is_set():
                    continue
                late = time.monotonic() >= waiter.deadline
                waiter.why = why or ("timeout" if late else "")
                if again and not late:
                    self.pending.append(waiter)
                else:
                    waiter.bundle = None if waiter.why else self.bundle
                    waiter.over.set()

    # --- what other threads ask the writer to record ---

    def _ask(self, act: Callable[[], Any]) -> Future:
        """Have the writer do `act` after everything it was asked before."""
        job: Future = Future()
        with self.desk:
            if not self.accepting:
                raise ConnectionAbortedError("the daemon is not running")
            self.requests.put((act, job))
        return job

    def _serve(self, wait_s: float = 0.0) -> bool:
        """Do the next thing that was asked for, waiting up to `wait_s` for one. False when there is none."""
        try:
            request = self.requests.get(timeout=wait_s)
        except queue.Empty:
            return False
        if request is not None and request[1].set_running_or_notify_cancel():
            act, job = request
            try:
                job.set_result(act())
            except BaseException as exc:  # noqa: BLE001 - it belongs to whoever asked
                job.set_exception(exc)
        return True

    def _serve_all(self) -> None:
        while self._serve():
            pass

    def record_trace(self, cursor: str, kind: str, refs: list, event_id: str, summary: str, *,
                     session: str = "", generation: Generation | None = None) -> dict[str, Any]:
        """Record one event and return its receipt once it is on disk. A receipt that says `unverified` or `duplicate`
        changed nothing, nor did a refusal. TimeoutError when the writer stayed busy: then it was not recorded and will not be."""
        def act() -> dict[str, Any]:
            with self.fence:  # what is opened meanwhile is noted in the store that is copied here
                b, opened, needed = self.bundle, self.opened(session), kind == "confirmed"
                _require(self.ready.is_set() and cursor == b.cursor and generation in (None, b.generation), "stale_generation")
                for ref in refs:  # all of it may have changed since the caller looked
                    if isinstance(ref, MediaRef):
                        now, seen = media_obs.resolve_endpoint(b.media_census, b.media_obs, media_obs.media_pointer(ref))
                        _require(now == ref, "stale_media_pointer")
                        _require(seen or needed or ref in opened, "invalid_pointer", "media")
                traces = copy.deepcopy(b.traces)  # readers keep the old store until this one is on disk
                receipt = traces.record(kind, refs, event_id=event_id, gen_cursor=cursor, summary=summary, session=session, live=True,
                                        verified_opens={r.source_id for r in refs} - {r.source_id for r in refs if endpoint_key(r) not in opened})
                if receipt["status"] == "recorded":
                    traces.save(self.index)
                    self.bundle = b._replace(traces=traces)
                return receipt

        job = self._ask(act)
        try:
            return job.result(TRACE_WAIT_S)
        except TimeoutError:
            if job.cancel():
                raise
            return job.result()  # it had just begun

    def buffer_coaccess(self, gen: Generation, source_id: str, session: str = "", keep: bool = True) -> bool | None:
        """Remember, in memory, that `session` opened a source of `Bundle.generation` and saw it verified. False if that
        is no longer the generation being served. Call it only for an `atlas_open` that succeeded. None when the writer is
        busy: it is noted later, but still before what this session asks to have recorded next. Without `keep` it only waits its turn."""
        try:
            job = self._ask(lambda: self.bundle is not None and (
                self.bundle.traces.buffer_coaccess(gen, source_id, session=session) if keep else gen == self.bundle.generation))
            return job.result(OPENED_WAIT_S)
        except TimeoutError:
            return None
        except ConnectionAbortedError:
            return False

    def opened(self, session: str) -> frozenset[tuple[Any, ...]]:
        """The keys of what `session` opened in the generation being served, as far as they are remembered."""
        with self.fence:
            return frozenset(self.opens.get(session, ()))

    def credit_open(self, gen: Generation, keys: Collection[tuple[Any, ...]], session: str = "") -> None:
        """Remember that `session` was given exactly these passages or places in media, if they are still what is served. Call it
        only after the last check of an `atlas_open` that succeeded, with the fence held since before that check."""
        with self.fence:
            if (b := self.bundle) is None or gen != b.generation or not (
                    keys := [k for k in keys if len(k) == 4 or media_obs.media_alive(b.media_census, b.media_obs)(k)]):
                return  # what earns nothing costs no session its place
            held = {k: None for k in self.opens.pop(session, {}) if k not in keys} | dict.fromkeys(keys)
            self.opens[session] = held  # most recent last, in both dicts
            for table, cap in ((held, MAX_VERIFIED_OPENS), (self.opens, MAX_BUFFERED_SESSIONS)):
                while len(table) > cap:
                    del table[next(iter(table))]

    def vouched(self, b: Bundle) -> Bundle:
        """`b` without the records that cite media whose bytes were not digested since the start, or since the file last looked
        different: a PDF is as it is indexed, but not read-only. They are kept, but nobody knows if they tell of this file."""
        known = lambda k: len(k) == 4 or k[0] not in self.retry and (
            not self.read_only and media_obs.media_modality(k[0]) == "pdf" or self.media_seen.get(k[0]) == (self.stats.get(k[0]), k[2]))
        traces = copy.copy(b.traces)
        traces.agent_notes, traces.conflict_trails = (
            [r for r in table if all(map(known, r["units"]))] for table in (traces.agent_notes, traces.conflict_trails))
        return b._replace(traces=traces)

    def _keep_coaccess(self) -> None:
        """Save what is still buffered. The last thing the writer does."""
        with self.fence:
            traces = copy.deepcopy(self.bundle and self.bundle.traces)
            if traces and (traces.flush_coaccess(self.bundle.generation, self.bundle.pin.source_obs) or self._traces_dirty):
                traces.save(self.index)

    @staticmethod
    def _findings_near(joined: bytes, secrets: Iterable[tuple[int, int]], start: int, end: int) -> tuple[tuple[int, int], ...]:
        """What the guard of the index finds in `joined[start:end]` and the `NEAR_BYTES` around it, and what either guard finds
        once that is on one line, in the bytes of `joined`. `secrets` are those of the whole document. To read all of a long one
        so takes a minute. Raises when a search does not end."""
        from . import _open_guard as g

        first, last = max(start - NEAR_BYTES, 0), min(end + NEAR_BYTES, len(joined))
        while first and joined[first] & 0xC0 == 0x80:  # inside a character
            first -= 1
        while last < len(joined) and joined[last] & 0xC0 == 0x80:
            last += 1
        near = joined[first:last]
        if first:  # a word or line that is cut there does not begin there: `mytoken: ` as `token: ` would own all that follows
            near = b"x" + near[1:]
        [known] = g.project_intervals(tuple(secrets), [(first, last)])
        found = g._coalesce([*known, *atlas.chunk.redact_source_bytes_v3(near)[1]])
        found = g._coalesce([*found, *g._folded_findings(near, found), *g._folded_cards(near)])
        return tuple((first + a, first + b) for a, b in found)

    @staticmethod
    def _long_keys(joined: bytes) -> tuple[tuple[int, int], ...]:
        """Private keys as the guard of the index knows them. Only these can be longer than `NEAR_BYTES` and unknown to the guard
        of deliveries, so they are looked for in the whole document, which is quick."""
        from . import _open_guard as g

        if b"KEY-----" not in joined:
            return ()
        text = joined.decode("utf-8")
        return g._byte_intervals(text, tuple(m.span() for m in re.finditer("\x00(?:[\x00\n]*\x00)?", atlas.chunk._scrub_pem_v3(text))))

    @staticmethod
    def _redacted_context(found: _Extract, p: Any, start: int, end: int, limit: int) -> str | None:
        """A guarded excerpt of an affected PDF page or workbook block, never a verified opening of it."""
        from . import _open_guard as g, _xlsx

        kind = p.locator.partition(":")[0]
        if kind not in ("pdf", "xlsx") or p.locator in found.withheld or "*" in found.withheld:
            return None
        try:
            joined, text = found.joined, found.joined.decode("utf-8")
            base = found.secrets if kind == "xlsx" else g._coalesce([
                *found.secrets, *atlas.chunk.redact_source_bytes_v3(joined)[1]])
            protected = g._coalesce([*base, *g._folded_findings(joined, base), *g._folded_cards(joined)])
            touching = tuple((a, b) for a, b in protected if a < end and b > start)
            if not touching:
                return None
            if kind == "pdf":
                pans = g._coalesce(g._byte_intervals(text, g._pan_intervals(text)))
                if any(not any(x <= a and b <= y for x, y in pans) for a, b in touching):
                    return None
            else:
                block = _xlsx.read_block(joined[start:end], begins=start)
                cells = {(c.start, c.end): c for c in block.cells}
                if any(a < block.header_end for a, _ in touching) or any((a, b) not in cells for a, b in touching):
                    return None  # a sheet name, a finding across cells, or an uncertain boundary is not recoverable
                affected = [cells[a, b] for a, b in touching]
                rows = {c.row for c in affected}
                unaffected = lambda c: c.value and all(not (a < c.end and b > c.start) for a, b in touching)
                if any(sum(bool(unaffected(c)) for c in block.cells if c.row == row) < 3 for row in rows):
                    return None
                allowed = lambda c: c.kind.removeprefix("cached:") == "number" or (
                    c.kind.removeprefix("cached:") == "text" and re.fullmatch(r"[A-Z0-9]{1,32}", c.value) is not None)
                if any(not allowed(c) for c in affected):
                    return None
            raw = joined[start:end]
            unit = atlas.chunk.RawUnit(p.source_id, p.source_version, 0, len(raw), hashlib.sha256(raw).hexdigest(),
                                       raw.decode("utf-8"), kind="derived", locator=p.locator, file_sha256=p.file_sha256,
                                       extractor_spec_sha256=p.extractor_spec_sha256)
            # Eligibility and delivery must use the same expanded findings, including folded cell values.
            document = g.GuardedDocument(joined, {p.locator: start}, protected, found.withheld)
            judged = g.guard_previews(document, [unit], source_id=p.source_id, title_rule=None,
                                      preview_chars=min(limit, 4096), scope_chars=0)
            if judged.failed or len(judged.shown) != 1:
                return None
            excerpt = judged.shown[0]
            content = excerpt.replace("[REDACTED]", "").strip()
            clipped = content.removesuffix("…")
            if len(clipped) > 1 and "[REDACTED]".startswith(clipped):
                return None
            if kind == "xlsx":
                header = raw.partition(b"\n")[0].decode("utf-8", "replace")
                if not excerpt.startswith(header):
                    return None
                after_header = excerpt[len(header):].replace("[REDACTED]", "")
                has_cell_value = any(
                    not (len(val.removesuffix("…")) > 1 and "[REDACTED]".startswith(val.removesuffix("…")))
                    and any(c.isalnum() for c in val)
                    for val in re.findall(
                        r'\["[A-Z]+","(?:cached:)?(?:text|number|bool|error|blank|formula)",(?:"([^"]*)"|(-?\d+(?:\.\d+)?))',
                        after_header,
                    )
                    for val in val if val
                )
                if not has_cell_value:
                    return None
            return excerpt if any(c.isalnum() for c in content) else None
        except Exception:  # noqa: BLE001 - an incomplete or ambiguous judgment keeps the strict refusal
            return None
    def derived_part(self, raw: bytes, p: Any, generation: Generation, following: Iterable[list] = (),
                     max_chars: int = 16000, paragraphs: Sequence[Sequence[Any]] | None = None, *, recover: bool = False) -> tuple:
        """Runs on `self.pdf`, for a workbook on its other threads. The whole page, paragraph or block of rows that a pointer of `generation` is in, where it begins in the text of
        its document, and the secrets of that text; a part that is withheld is one from end to end. Then how many pages there
        are, or of a workbook its sheets, and the eligible text and place of the parts of `following`, one list for each part, within `max_chars` altogether.
        Last the locators of all parts that are withheld, judged from these very bytes and not from what was saved.
        Verification stops at the first blank, protected, unverifiable or non-fitting part. A document read lately is not extracted
        again, but everything the pointers say of it is checked again, against the bytes just read.
        Of a Word file, what only the guard of the index finds in a paragraph and near it withholds that paragraph too. With
        `paragraphs`, the pointers of each paragraph that may follow, in order, the last result is `_paragraphs_after`."""
        from . import _open_guard

        e, refuse = atlas.extract, atlas.extract.SpanVerificationError
        raw, container, _ = e._check_identity(raw, p.file_sha256, p.locator)
        spec_of, extract = e.container_reader(container)
        spec = e.spec_sha256(spec_of())
        if p.extractor_spec_sha256 != spec:
            raise refuse("extractor_spec_mismatch")
        served = lambda: self.bundle is not None and self.bundle.generation == generation
        made_of = p.file_sha256, spec
        key = p.source_id, *made_of, _open_guard.GUARD_VERSION  # a judgment by other rules is none
        if (found := self.extracts.get(key)) is not None:
            if not served():
                raise refuse("stale_generation")
            failed = False
        else:
            try:
                extracted = extract(raw)
            except e.ContainerExtractionError as exc:
                raise refuse("extraction_failed", exc.reason) from exc
            if (extracted.file_sha256, extracted.extractor_spec_sha256) != made_of:
                raise refuse("extraction_failed", "re-extraction identity drifted")
            text = _open_guard.guard_document(raw, source_id=p.source_id, segments=extracted.segments)
            secrets = _open_guard._coalesce([*text.secrets, *self._long_keys(text.joined)]) if container == "docx" else text.secrets
            found = _Extract(text.joined, _Parts((part.locator, at, at + len(part.utf8_bytes)) for part in extracted.segments
                                                 for at in [text.begins[part.locator]]), secrets, text.withheld,
                             extracted.total_pages or 0, tuple(sheet._replace(name=name) for sheet, name in zip(
                                 extracted.sheets, _open_guard.shown_sheet_names(text, extracted.sheets), strict=True)))
            failed = text.failed

        def part(q: Any) -> tuple[bytes, int, int]:
            if (q.file_sha256, q.extractor_spec_sha256) != made_of:
                raise refuse("extractor_spec_mismatch")
            if len(places := found.parts.find(q.locator)) != 1:
                raise refuse("locator_duplicate" if places else "locator_missing")
            _, start, end = found.parts[places[0]]
            e._check_span(text := found.joined[start:end], q.utf8_start, q.utf8_end, q.derived_span_sha256)
            return text, start, end

        judged, near = (0, 0), ()  # what was read so far for a Word file, and what was found there

        def protected(at: str, start: int, end: int, q: Any, ahead: int = 0) -> bool:
            """Whether any of this part is withheld. `ahead`: bytes after it that will be asked for next, to read them only once."""
            nonlocal judged, near
            if at in found.withheld or any(_open_guard.project_intervals(found.secrets, [(start, end)])):
                return True
            if container != "docx":
                return False
            start, end, ahead = self._to_judge(q, start, end, ahead)
            if not judged[0] <= start <= end <= judged[1]:
                near = self._findings_near(found.joined, found.secrets, start, end + ahead)
                judged = start, end + ahead
            return any(_open_guard.project_intervals(near, [(start, end)]))

        (text, start, end), more = part(p), []
        room = max_chars - len(text.decode("utf-8"))
        try:
            refused = protected(p.locator, start, end, p, 0 if paragraphs is None else max(room, 0))
        except Exception:  # noqa: BLE001 - whatever stopped the search, the part was not judged to its end
            refused = failed = True
        if served() and not failed:  # else what was read may already be out of date, or was not judged to its end
            self.extracts.put(key, found)
        recovery = self._redacted_context(found, p, start, end, min(max_chars, 4096)) if recover and refused and not failed else None
        if refused:
            following, paragraphs = (), None
        for pointers in following:
            if room <= 0:
                break
            try:
                q = pointers[0]
                candidate, begins, finish = [part(unit) for unit in pointers][0]
            except refuse:
                break
            told = candidate.decode("utf-8")
            if not told.strip() or len(told) > room or protected(q.locator, begins, finish, q):
                break
            more.append((candidate, begins))
            room -= len(told)
        after = None if paragraphs is None else self._paragraphs_after(
            found, p, made_of, paragraphs, lambda *of: protected(*of, max(room, 0)))
        whole = p.locator in found.withheld or refused and container == "docx"
        return text, start, ((start, end),) if whole else found.secrets, found.sheets or found.pages, more, found.withheld, after, recovery

    @staticmethod
    def _to_judge(q: Any, start: int, end: int, ahead: int = 0) -> tuple[int, int, int]:
        """What to read of a paragraph of a Word file: all of it, but of one so long that only the passage `q` of it is ever given,
        that passage. The guard of deliveries has read all of it anyway."""
        if end - start > _scope_open.MAX_TEXT_SCOPE_BYTES:
            return start + q.utf8_start, start + q.utf8_end, 0
        return start, end, ahead

    @classmethod
    def _paragraphs_after(cls, found: _Extract, p: Any, made_of: tuple[str, str], paragraphs: Sequence[Sequence[Any]],
                          protected: Callable[..., bool]) -> Iterator[tuple[bytes, tuple[Any, ...]]]:
        """The text and the passages of each paragraph that the document itself has after the one of `p`, and last nothing if it
        has no more. Each is given only if the passages said to be it are exactly its text from end to end and neither guard
        finds anything in it now; the first that is not ends the row before it. A paragraph is looked at when it is asked for,
        so none is that nobody needs. This only reads `found`, so any thread may ask, but one at a time."""
        from . import _open_guard

        e, given = atlas.extract, iter(paragraphs)
        for at, start, end in map(found.parts.__getitem__, range(found.parts.find(p.locator)[0] + 1, len(found.parts))):
            try:
                text = found.joined[start:end]
                units = sorted(next(given, ()), key=lambda q: (q.utf8_start, q.unit_id))
                reached = 0
                for q in units:
                    if (q.source_id, q.locator, q.file_sha256, q.extractor_spec_sha256) != (p.source_id, at, *made_of):
                        raise e.SpanVerificationError("locator_missing")
                    e._check_span(text, q.utf8_start, q.utf8_end, q.derived_span_sha256)
                    if q.utf8_start > reached:
                        raise e.SpanVerificationError("offset_range")
                    reached = max(reached, q.utf8_end)
                if not units or reached != len(text) or protected(at, start, end, units[0]) or (
                        not _open_guard.is_clean_passage(found.joined, *cls._to_judge(units[0], start, end)[:2])):
                    return
            except Exception:  # noqa: BLE001 - whatever is wrong with it, nothing is told of it
                return
            yield text, tuple(units)
        yield b"", ()

    def render_page(self, source_id: str, raw: bytes, page: int, dpi: int, raw_sha256: str, *, page_signature: str | None = None,
                    **allowed: Any) -> tuple[Any, int]:
        """Runs on `self.pdf`, for a caller that holds a `visual_slot` since before it read `raw`. The picture of one page, and how
        many there are. Which pages have a secret in their text is found once for the same bytes. A page whose signature is not
        known is given one now: text alone never clears a page of which no signature can be made."""
        from . import visual_open

        render = getattr(visual_open.render_pdf_page, "__wrapped__", visual_open.render_pdf_page)  # without a slot of its own

        if (known := self.pdf_scans.get(raw_sha256)) is not None:
            self.pdf_scans.move_to_end(raw_sha256)
        try:
            if known is None:
                scan = visual_open.scan_pdf_text(raw)
                with contextlib.closing(atlas.extract._open_pdf(atlas.extract._load_fitz(), raw)) as doc:
                    known = scan, doc.page_count
                self.pdf_scans[scan.raw_sha256] = known
                while len(self.pdf_scans) > MAX_PDF_SCANS:
                    self.pdf_scans.popitem(last=False)
            if page_signature is None and 0 <= page < known[1]:
                page_signature = self._signed(raw, page)
            return render(source_id, raw, page, dpi, raw_sha256=raw_sha256, scan=known[0], page_signature=page_signature, **allowed), known[1]
        finally:
            atlas.extract._load_fitz().TOOLS.store_shrink(100)  # decoded pictures, of which it would keep up to 256 MiB

    @staticmethod
    def _signed(raw: bytes, page: int) -> str:
        """The signature of a page as the process that reads media would make it."""
        from .media_worker import page_forms, v2_page_dep_sig

        try:
            with contextlib.closing(atlas.extract._open_pdf(atlas.extract._load_fitz(), raw)) as doc:
                shown = doc.load_page(page)
                return v2_page_dep_sig(shown, page, page_forms(shown, time.monotonic() + SIGN_S))
        except Exception:  # noqa: BLE001 - whatever a damaged page raises
            return "unknown"

    @contextlib.contextmanager
    def media_file(self, source_id: str) -> Iterator[tuple[BinaryIO, int]]:
        """An open handle on exactly this file of the folder, and its size. OSError if it is not that, or not any more."""
        c, path, custody = atlas.chunk, self.root / source_id, (self.root, (self.index,))
        with _open_without_blocking(path) as stream:
            check = lambda: c._verify_scanned_handle(c._canonical_handle_path(stream.fileno()), path, *custody)
            check()
            yield stream, os.fstat(stream.fileno()).st_size
            check()

    # --- parts of videos, for somebody who waits ---

    def video_rows(self, store: MediaObservationStore, source: MediaSource, start_ms: int = 0, end_ms: int | None = None) -> Any:
        """What was measured of the seconds of a video that lie in `[start_ms, end_ms)`, copied from files of which every byte was checked, or
        None if there is nothing or one of them is not what it should be. Then that video is measured again."""
        import numpy as np
        from . import temporal

        spec = temporal.temporal_spec()
        if (state := store.video_temporal_state(source, spec)) is None:
            return None
        named = [s for s in state["shards"] if s["end_ms"] > start_ms and (end_ms is None or s["start_ms"] < end_ms)]
        try:
            rows = [np.array(temporal.load_reference(self.shard_folder, source[:3], spec, s)) for s in named]
        except (ValueError, OSError) as exc:
            print(f"atlas: the measurements of a video could not be read: {getattr(exc, 'reason', type(exc).__name__)}", file=sys.stderr)
            if self.bundle.media_obs is store:  # else the files may only have been joined meanwhile
                self._look_after_shards(source.source_id)
                self.wake.set()
            return None
        if not rows:
            return None
        rows = np.concatenate(rows)
        begins = rows["start_ms"].astype(np.int64)
        return rows[(begins + rows["duration_ms"] > start_ms) & (begins < (math.inf if end_ms is None else end_ms))]

    @staticmethod
    def _show_custody(seen: Bundle) -> dict[str, Any]:
        return {"generation": list(seen.generation), "media_rev": seen.media_census.media_rev, "policy_digest": seen.media_obs.policy_digest}

    def _read_video(self, seen: Bundle, source: MediaSource, *, deadline: float | None = None, **about: Any) -> Future:
        """Have a process of its own read a part of a current video, which starts at once or not at all: OSError if there is no place or no
        memory for it, or if it is past `deadline` once it is admitted. Then it is ended, or after `SHOW_WAIT_S` without one. No other work can be admitted between when this is and when it has begun, and what
        was promised to work that only just began counts as used."""
        wait = -1.0 if deadline is None else max(0.0, deadline - time.monotonic())
        if not self._scheduler.acquire(timeout=wait):
            raise OSError("timeout")
        try:
            if self._showing():
                raise OSError("busy")
            try:
                room = VIDEO_ROOM + self._unseen_room()
                atlas.ram_guard.admit_host_ram_allocation(room, "reading a video")
                atlas.ram_guard.admit_process_tree_rss(room, "reading a video", extra_pids=self._worker_pids())
            except RuntimeError as exc:
                raise OSError("no memory") from exc
            remaining = SHOW_WAIT_S if deadline is None else deadline - time.monotonic()  # only now: getting here may have taken long
            if remaining <= 0:
                raise OSError("timeout")
            future = self._show_sup.try_start(MEDIA_MODULE, {"custody": self._show_custody(seen), "videos": [{
                **dict(zip(("source_id", "occurrence_id", "raw_sha256"), source)), "path": str(self.root / source.source_id),
                "corpus_root": str(self.root), "index_dir": str(self.index), **about}]}, timeout_s=remaining)
        finally:
            self._scheduler.release()
        future.add_done_callback(self._show_over)
        if future.done() and future.result().status in ("busy", "closed", "start_failed", "containment_error"):
            raise OSError(future.result().status)
        return future

    def _show_over(self, _future: Future) -> None:
        """Its place is free by now: what waited for that goes on."""
        with self._scheduler:
            self._scheduler.notify_all()
        self.wake.set()

    def _found_in(self, result: WorkerResult, source: MediaSource, seen: Bundle) -> dict[str, Any]:
        """The answer to exactly what was asked, about exactly this file, empty if there is none. Whether it succeeded is in its `status`."""
        answer = result.payload or {}
        [found] = answer.get("results") or [{}]
        return found if (result.ok and answer.get("status") == "ok" and answer.get("custody") == self._show_custody(seen)
                         and tuple(found.get(k) for k in ("source_id", "occurrence_id", "raw_sha256")) == source[:3]) else {}

    def remember_secrets(self, source: MediaSource, moments: Iterable[int], digests: Iterable[str] = ()) -> None:
        """From now on no picture of these milliseconds, and no such tile, of exactly this file is given to anybody."""
        with self.fence:
            self.secret_moments.setdefault(source[:3], set()).update(moments)
            self.secret_tiles.update((*source[:3], digest) for digest in digests)

    def is_secret(self, source: MediaSource, span: tuple[int, int], digests: Iterable[str] = ()) -> bool:
        """Whether a secret was seen in a part of a video, or in one of these tiles, since the start. What was seen before that, or by what
        reads keyframes, is in the published observations. An answer holds only as long as the caller holds the fence."""
        with self.fence:
            return (any((*source[:3], digest) in self.secret_tiles for digest in digests)
                    or any(media_obs.secret_touches(ms, span) for ms in self.secret_moments.get(source[:3], ())))

    def shown_keyframe(self, seen: Bundle, source: MediaSource | None, locator: str, spec: str | None = None) -> dict[str, Any] | None:
        """What was read in the picture of one moment of a current video, if that very picture may be shown: all of it was read, as it is read
        now, and no secret was ever seen in it or at its edge. None otherwise. Whoever leads to it and whoever shows it asks this, and an
        answer holds only as long as the caller holds the fence. `spec` is that of `extractor_spec`, if it is known."""
        from .media_worker import extractor_spec

        census, store, ms = seen.media_census, seen.media_obs, video_moment(locator)
        if ms is None or source is None or source.modality != "video" or census is None or store is None or not census.is_active(*source[:3]):
            return None
        spec, whole = spec or extractor_spec(), {"ocr_status": "ok", "pixels_inspected": True, "full_page_inspected": True, "secret_hits": 0}
        found = [r for r in map(store.observations.__getitem__, store.source_index.get(source.source_id, ()))
                 if (r["modality"], r["locator"], r["extractor_spec"]) == ("video_keyframe", locator, spec)
                 and all(r[name] == getattr(source, name) for name in ("source_id", "occurrence_id", "raw_sha256"))]
        if (len(found) != 1 or any(type(found[0]["metadata"].get(k)) is not type(v) or found[0]["metadata"][k] != v for k, v in whole.items())
                or not re.fullmatch("[0-9a-f]{64}", found[0]["render_png_sha256"] or "")
                or store.pixel_inspection(census, source.source_id, locator) != "clean"
                or store.pixel_inspection(census, source.source_id, f"video:t={ms}..{ms + 1}") == "secret" or self.is_secret(source, (ms, ms + 1))):
            return None
        return found[0]

    def _read_now(self, seen: Bundle, source: MediaSource, **about: Any) -> tuple[dict[str, Any], str]:
        """What a process of its own found in a part of a video for somebody who waits, and what became of it."""
        from . import visual_open

        try:
            result = self._read_video(seen, source, **about).result(SHOW_WAIT_S + 15)
        except (OSError, TimeoutError):
            raise visual_open.VisualOpenError("visual_busy", "retry shortly") from None
        found = self._found_in(result, source, seen)
        return found, found.get("status", result.status)

    @staticmethod
    def _not_shown(status: str) -> Exception:
        from . import visual_open

        print(f"atlas: a part of a video could not be shown: {status}", file=sys.stderr)
        return visual_open.VisualOpenError({
            **dict.fromkeys(("deferred", "unreadable", "timeout", "cancelled", "closed"), "visual_busy"), "unavailable": "visual_unavailable",
            "memory_budget_exceeded": "visual_memory_budget_exceeded", "decoder_memory_limit": "visual_decoder_memory_limit",
            "input_too_large": "visual_video_too_large"}.get(
                status, status if status.startswith(("visual_", "stale_")) else "visual_input_malformed"))

    def show_keyframe(self, seen: Bundle, source: MediaSource, record: Mapping[str, Any]) -> tuple[Any, dict[str, Any]]:
        """`(VisualRender, {"layout", "frame_ms"})` of the picture that `shown_keyframe` gave `record` of, made again to the last byte, for a
        caller that holds a `visual_slot` and asks it again before it lets go of the picture."""
        import base64
        from . import visual_open

        visual_open._check_source(source.source_id)
        ms, digest = video_moment(record["locator"]), record["render_png_sha256"]
        found, status = self._read_now(seen, source, keyframe=[ms, digest])
        if status != "ok" or not (told := found.get("keyframe")):
            raise self._not_shown(status)
        png = base64.b64decode(told["png_b64"], validate=True)
        if hashlib.sha256(png).hexdigest() != digest or len(png) > visual_open.MAX_PNG_BYTES or told["frame_ms"] != ms:
            raise visual_open.VisualOpenError("visual_keyframe_mismatch")
        return visual_open.VisualRender(png, digest, told["width"], told["height"], None, False, "inspected"), {"layout": [1, 1], "frame_ms": [ms]}

    def show_video(self, seen: Bundle, source: MediaSource, start_ms: int, end_ms: int, *, inspection: str | None,
                   allow_uninspected_visual: bool) -> tuple[Any, dict[str, Any], tuple[str, ...]]:
        """`(VisualRender, {"layout", "frame_ms", perhaps "redacted_tiles"}, digests of its tiles)` of a part of a video, for a caller that holds a `visual_slot` and asks
        `is_secret` again before it lets go of them. What was found in each tile is remembered: a secret at once and for good."""
        import base64
        from . import visual_open

        refuse = visual_open.VisualOpenError
        visual_open._check_source(source.source_id)
        if inspection == "secret" or self.is_secret(source, (start_ms, end_ms)):
            raise refuse("secret_refused", "text recognized in this part of the video looks like a credential")
        with self._show_lock:
            known = {digest: text for (at, digest), text in self.clean_tiles.items() if at == source}
        found, status = self._read_now(seen, source, sheet=[start_ms, end_ms], known_tiles=known, allow_uninspected_visual=allow_uninspected_visual)
        tiles = found.get("tiles", ())
        if secrets := {at: digest for at, digest, verdict in tiles if verdict == "secret"}:
            self.remember_secrets(source, secrets, secrets.values())
            with contextlib.suppress(Exception):  # the writer is busy, or the disk is full: it is refused all the same, and written down later
                self._ask(self._keep_secrets).result(OPENED_WAIT_S)
        with self._show_lock:
            for digest, text in found.get("tile_texts", {}).items():
                self.clean_tiles[source, digest] = text
                self.clean_tiles.move_to_end((source, digest))
            while len(self.clean_tiles) > MAX_CLEAN_TILES:
                self.clean_tiles.popitem(last=False)
        sheet = found.get("sheet")
        if secrets or status == "secret_refused":
            raise refuse("secret_refused", "text recognized in a picture of this part looks like a credential")
        if status != "ok" or not sheet:
            raise self._not_shown(status)
        png = base64.b64decode(sheet["png_b64"], validate=True)
        times = [at for at, *_ in tiles]  # nothing is shown of which it was not said when it is from and what was found in it
        if (hashlib.sha256(png).hexdigest() != sheet["png_sha256"] or len(png) > visual_open.MAX_PNG_BYTES or not times
                or times != sheet["frame_ms"] or not all(start_ms <= at < end_ms for at in times)
                or not set(sheet.get("redacted_tiles", ())) <= set(times)):
            raise refuse("visual_input_malformed")
        if (sheet["pixels"] != "inspected" or any(verdict != "clean" for *_, verdict in tiles)) and allow_uninspected_visual is not True:
            raise refuse("visual_uninspected_pixels")
        return visual_open.VisualRender(png, sheet["png_sha256"], sheet["width"], sheet["height"], None, sheet["quantized"], sheet["pixels"]), {
            k: sheet[k] for k in ("layout", "frame_ms", "redacted_tiles") if k in sheet}, tuple(digest for _, digest, _ in tiles)

    def _keep_secrets(self) -> None:
        """Write down the secrets that were seen in the current videos and are not yet known there. The writer does this when one is found, and
        in quiet time until it succeeds."""
        with self.fence:
            moments = {key: {video_at(ms) for ms in found} for key, found in self.secret_moments.items()}
        if not moments or self.read_only or (seen := self.bundle) is None:
            return
        store, more = _own_copy(seen.media_obs), False
        for key, places in moments.items():
            if seen.media_census.is_active(*key):
                if new := {place for place in places if store.pixel_inspection(seen.media_census, key[0], place) != "secret"}:
                    store.note_secret_pixels(seen.media_census, seen.media_census.sources[key[0]], sorted(new))
                    more = True
        if more:
            self._publish_media(seen, seen.media_census, store)

    def look_closer(self, seen: Bundle, parts: Sequence[tuple[MediaSource, int, int]], deadline: float,
                    region: Sequence[int] | None = None) -> tuple[dict[Any, dict[str, Any]], str]:
        """What a closer look finds in up to three short parts of videos, or in a region of their pictures, by part, and what became of those
        that are not there: `pending` if another one is under way, `unavailable` if this computer has something else to do or no memory, or
        if it saw too little or was not over by `deadline`, when it is ended. What it finds is remembered while the measurements that led
        to it are the current ones."""
        from .media_worker import MAX_REFINED, MAX_REFINED_MS
        from .temporal import is_enough, temporal_spec

        spec, region = temporal_spec(), tuple(region) if region else None
        keys = {part: (*part, spec, tuple(shards), region) for part in parts if (shards := seen.media_obs.span_shards(part[0], part[1:], spec))}

        def known() -> dict[Any, dict[str, Any]]:
            with self._show_lock:
                return {part: found for part, key in keys.items() if (found := self.closer.get(key)) is not None}

        done, wanted, room = known(), [], MAX_REFINED_MS
        for part in [part for part in parts if part in keys][:MAX_REFINED]:
            if (size := part[2] - part[1]) <= room:
                wanted, room = [*wanted, part], room - size
        for source in dict.fromkeys(part[0] for part in wanted):
            due = [part for part in wanted if part[0] == source and part not in done]
            if not due:
                continue
            if (self.media_job is not None or self.job is not None or self._bg_worker_reserved or self._worker_sup.is_slot_occupied()
                    or (left := deadline - time.monotonic()) <= 0):
                return known(), "unavailable"
            if self._showing():
                return known(), "pending"
            try:  # it stops by itself in time to tell what it has, and is ended if it does not
                result = self._read_video(seen, source, refine=[[a, b] for _, a, b in due], region=[*region] if region else None, deadline=deadline,
                                          refine_until_ms=int((time.time() + left - min(0.3, left / 4)) * 1000)).result(max(0.0, deadline - time.monotonic()))
            except (OSError, TimeoutError):
                return known(), "unavailable"
            found = self._found_in(result, source, seen)
            with self._show_lock:
                if time.monotonic() > deadline:  # it came too late, and is not kept either
                    break
                for one in found.get("refined", ()) if found.get("status") == "ok" else ():
                    if (part := (source, one["start_ms"], one["end_ms"])) in due and is_enough(one):
                        self.closer[keys[part]] = one
                while len(self.closer) > MAX_CLOSER:
                    self.closer.popitem(last=False)
        return known(), "unavailable"

    def _open_index(self) -> None:
        from . import __main__ as cli
        saved, manifest = self.index / "living.v1.json", self.index / "manifest.json"
        chosen = json.loads(saved.read_bytes()) if saved.exists() else {}  # what a later automatic start must repeat
        chosen.update({k: v for k in ("containers", "encoder", "onnx_model") if (v := self.options[k]) is not None})
        if chosen.get("onnx_model"):
            chosen.setdefault("encoder", "onnx")
        opened = self._stat(manifest)  # before it is read: one that another process saves meanwhile is seen as newer
        meta = json.loads(manifest.read_bytes()) if manifest.exists() else None
        # An index that was only built to answer sooner says which one it is: any other hash index stays what it is.
        intent = chosen.pop("provisional_onnx_target", None)
        provisional = (meta is not None and isinstance(intent, dict) and chosen.get("encoder") != "hash"
                       and str(meta.get("encoder_id")).startswith("hash-") and intent.get("lineage_id") == meta.get("lineage_id"))
        self.chosen, self.target = {**chosen, **({"provisional_onnx_target": intent} if provisional else {})}, None
        self._save_chosen()
        self.policy, _ = cli.resolve_container_policy(chosen.get("containers"), meta, fresh_default=True)
        if meta is None and not chosen.get("encoder"):  # words come first either way: a model is looked for and tried meanwhile
            self.encoder_mode, self.encoder_reason, self.read_only = "hash", "a local model is being looked for", False
            if self.search is None:
                search = ThreadPoolExecutor(1, "atlas-model")
                self.search = search, search.submit(atlas.embed.resolve_living_encoder_spec, None, dict(chosen))
            self.encoder = atlas.HashingEncoder(dim=256, version=2)
            return
        spec = atlas.embed.resolve_living_encoder_spec(meta, chosen)
        self.encoder_mode, self.encoder_reason, self.read_only = spec.encoder_mode, spec.reason, spec.read_only
        if meta is None:
            self._aim(spec)
            self.encoder = atlas.HashingEncoder(dim=256, version=2)
            return
        if self.read_only:  # never load PyTorch, or change an index's encoder, behind the user's back
            self.notices = [f"This older index is served read-only by word search: {spec.reason}. To keep it current, use a new"
                            " --index folder" + " or --onnx-model" * str(spec.encoder_id).startswith("onnx:")]
        elif provisional:
            try:
                wanted, why = atlas.embed.resolve_living_encoder_spec(None, chosen), "no usable model"
            except PermissionError:
                wanted, why = None, "model is on another computer"
            except (OSError, ValueError):
                wanted, why = None, "model could not be loaded"
            if wanted is not None and wanted.onnx_model:
                self.target, self.encoder_reason = wanted, "until the ONNX index is built"
            else:  # it is built once the model is back
                self.notices = [f"The ONNX index was not finished and its model is missing ({why[:200]}). Search is by words."]
        elif spec.encoder_mode == "hash" and chosen.get("encoder") == "onnx":
            self.notices = ["Built without the ONNX model, so it is not used. To search by meaning, use a new --index."]
        encoder = _NoEncoder() if self.read_only else atlas.embed.make_living_onnx_encoder(spec) if spec.onnx_model else (
            cli._infer_encoder_from_manifest(self.index, None, device="cpu", meta=meta))
        self.atlas = atlas.Atlas.load(self.index, encoder, mmap=True, load_dense=not self.read_only)
        self.manifest_stat = opened
        self._note()
        self.encoder, self.warm_due = encoder, spec.encoder_mode == "onnx" and self.bundle is None

    def _warm_up(self) -> None:
        """Once an index that was opened again is served: load its search model on a thread of its own, so that the first
        question need not wait for it. Whatever keeps it from that, the first question loads the model as before."""
        if (not self.warm_due or self.job or self.media_job or self.encoding or self._bg_unreaped or self._showing()
                or self._bg_worker_reserved or self._worker_sup.is_slot_occupied()
                or self._worker_sup.active_worker_pid() is not None):
            return
        self.warm_due, encoder = False, self.encoder
        if getattr(encoder, "_sess", None) is not None:  # an edit was encoded already
            return

        def load() -> None:
            try:
                if not self.stopping.is_set():
                    with self._scheduler:
                        room = WARM_ROOM + (VIDEO_ROOM if self._showing() else 0)  # one that began meanwhile may not hold it yet
                        atlas.ram_guard.admit_host_ram_allocation(room, "loading the search model")
                        atlas.ram_guard.admit_process_tree_rss(room, "loading the search model", extra_pids=self._worker_pids())
                    encoder.encode_queries(["ready"])
            except Exception as exc:  # noqa: BLE001 - nothing depends on it
                print(f"atlas: the search model was not loaded ahead: {type(exc).__name__}: {exc}", file=sys.stderr)

        thread = threading.Thread(target=load, name="atlas-warm", daemon=True)
        with contextlib.suppress(RuntimeError):  # no thread is available
            thread.start()
            self.warming = thread

    def _is_warming(self) -> bool:
        return self.warming is not None and self.warming.is_alive()

    def _aim(self, spec: Any) -> None:
        """Of a fresh index: it is made of words first, and `_encode` then builds the one that `spec` asks for."""
        self.encoder_mode, self.encoder_reason = "hash", spec.reason
        if spec.onnx_model:
            self.target, self.encoder_reason = spec, "until the ONNX index is built"

    def _await_model(self) -> None:
        if self.search is not None:
            (search, found), self.search = self.search, None
            search.shutdown()
            try:
                self._aim(found.result())
            except Exception:
                self.encoder = None  # the next attempt looks again
                raise

    def _save_chosen(self) -> None:
        atlas.snapshot.write_sidecar_atomic(self.index / "living.v1.json", json.dumps(self.chosen).encode())

    def _promise(self, built: Any) -> Callable[[str], None] | None:
        """Called just before the first index is published: writes down that the ONNX index is still to replace it."""
        if self.target is None:
            return None

        def write(_token: str) -> None:
            self.chosen["provisional_onnx_target"] = {"lineage_id": str(built.snapshot.lineage_id), "dim": self.target.dim,
                                                      "onnx_model": str(self.target.onnx_model)}
            self._save_chosen()
        return write

    def _note(self) -> None:
        """Remember the current generation as a step of its own, so that two commits never become one history entry."""
        pin = self.atlas.head().payload
        gen = Generation.of(pin)
        prior = next((s for s in self.steps if s.generation == gen), None)
        others = [s for s in self.steps if s.generation != gen]
        units, derived = (prior.units, prior.derived_parts) if prior is not None else (None, None)
        if prior is None and (self.bundle is None or (bool(others) and self.bundle.generation != gen)):
            prev = others[-1] if others else None
            prev_units, prev_parts = ((prev.units or {}), (prev.derived_parts or {})) if prev is not None else ({}, {})
            seen = {id(v): max(1, len(v)) for st in others for m in (st.units, st.derived_parts) if m is not None
                    for v in m.values() if v is not None}
            used = sum(seen.values())
            slots = sum(len(m) for st in others for m in (st.units, st.derived_parts) if m is not None)
            budget, raw_units, pointers = max(0, MAX_STEP_DETAIL_ENTRIES), pin._generation.source_to_units, pin.pointers
            slot_cap, units, derived = budget * 8, {}, {}

            def keep(target: dict[str, Any], sid: str, value: Any) -> None:
                nonlocal slots, used
                if slots >= slot_cap:
                    return
                if value is None:
                    if used < budget and len(units) + len(derived) < budget:
                        target[sid], slots = None, slots + 1
                elif id(value) in seen:
                    target[sid], slots = value, slots + 1
                elif used + (cost := max(1, len(value))) <= budget:
                    seen[id(value)], used = cost, used + cost
                    target[sid], slots = value, slots + 1

            for sid, e in pin.source_obs.items():
                uids = raw_units.get(sid, ())
                over, need, old_u = len(uids) > MAX_LOCATORS, max(1, len(uids)), prev_units.get(sid)
                if over:
                    keep(units, sid, None)
                elif slots < slot_cap and (used + need <= budget or old_u is not None):
                    u = tuple(int(i) for i in uids)
                    keep(units, sid, old_u if old_u is not None and old_u == u else u)
                if e.get("kind") == "derived":
                    old_p = prev_parts.get(sid)
                    if over:
                        keep(derived, sid, None)
                    elif slots < slot_cap and (used + need <= budget or old_p is not None):
                        p = frozenset((str(ptr.locator), int(ptr.utf8_start), str(ptr.derived_span_sha256))
                                      for i in uids for ptr in (pointers[int(i)],))
                        keep(derived, sid, old_p if old_p is not None and old_p == p else p)
        self.steps = [
            *others,
            _Step(gen, pin.source_obs, pin.active_set, units, derived, int(getattr(pin._generation, "uid_epoch", 0))),
        ]

    def _committed(self) -> None:
        self.mapped = False
        self._cancel_scoring()
        self._note()

    def _reopen(self) -> bool:
        """Serve what was just committed from its files; False if another process has saved since. Everything indexing held
        goes first: small objects loaded beside it would share its memory blocks, which are returned only once empty."""
        committed, encoder, stat = Generation.of(self.atlas.snapshot), self.encoder, self._stat(self.index / "manifest.json")
        self.atlas = self.encoder = None  # if loading fails, the next check opens the saved index again
        gc.collect()
        self.atlas = atlas.Atlas.load(self.index, encoder, mmap=True)
        self.encoder, self.mapped = encoder, True
        self.manifest_stat = stat
        self._note()
        return self.steps[-1].generation == committed

    def _stat(self, path: str | Path) -> tuple[int, int] | None:
        with contextlib.suppress(OSError):
            st = os.stat(self.root / path)
            return st.st_mtime_ns, st.st_size

    def _manifest_sha256(self) -> str | None:
        """Of the saved index as it is on disk now, None if there is none."""
        with contextlib.suppress(FileNotFoundError):
            return hashlib.sha256((self.index / "manifest.json").read_bytes()).hexdigest()

    def _scan(self, stats: Mapping[str, tuple[int, int]], only: set[str], census: Mapping[str, Any]) -> Any:
        """Read `only` these sources; changed containers are listed for one-at-a-time reading, not held."""
        c, scan = atlas.chunk, atlas.chunk.DirectoryScan([], [], [], [])
        known = atlas.__main__._census_skip_sha256({"source_census": census}, self.policy)
        for sid in sorted(only):
            self._serve_all()
            if self.stopping.is_set():
                raise InterruptedError("stopping")
            container = c.container_kind(sid) is not None  # switched off, it is left out: never indexed as raw text
            if container and (not self.policy or 0 < stats[sid][1] <= atlas.extract.MAX_CONTAINER_BYTES and (
                    sid not in known or self.stats.get(sid, stats[sid]) != stats[sid])):
                (scan.deferred if self.policy else scan.excluded).append(sid)
                continue
            try:  # digested and classified as a stream; bytes are kept only if the digest is new
                raw = c._read_scanned_file(self.root / sid, self.root, (self.index,), MAX_TEXT_BYTES,
                                           known.get(sid, "0" * 64), container=container)
            except OSError as exc:
                if isinstance(exc, c.CustodyViolationError):
                    raise
                scan.errors.append((sid, type(exc).__name__))
                continue
            (scan.unchanged if raw is c._UNCHANGED else scan.excluded if not isinstance(raw, bytes) else
             scan.sources if raw else scan.empty).append((sid, raw) if isinstance(raw, bytes) and raw else sid)
        return scan

    def _payloads(self, scan: Any, stats: Mapping[str, Any], unread: set[str]) -> Iterator[tuple[str, bytes]]:
        """Changed sources, one container resident at a time; `atlas_open` can check a PDF between two of them.
        A container that cannot be read, or that moved while it was, keeps its indexed version and joins `unread`."""
        held, todo = dict(scan.sources), sorted((*dict(scan.sources), *scan.deferred))
        for n, sid in enumerate(todo, 1):
            self.detail = f"reading file {n} of {len(todo)}"
            self._serve_all()
            if self.stopping.is_set():
                raise InterruptedError("stopping")
            raw = held.pop(sid, None)
            if raw is None:
                try:
                    raw = atlas.chunk._read_scanned_file(self.root / sid, self.root, (self.index,), MAX_TEXT_BYTES, container=True)
                except atlas.chunk.CustodyViolationError:
                    raise
                except OSError:
                    pass
                if not isinstance(raw, bytes) or not raw or self._stat(sid) != stats[sid]:
                    unread.add(sid)
            if sid not in unread and (self.atlas is None or not atlas.snapshot.source_unchanged(
                    self.atlas.snapshot, sid, hashlib.sha256(raw).hexdigest(), include_containers=self.policy)):
                self.staging = raw
                try:
                    yield sid, raw  # the engine extracts it before it asks for the next one
                    try:
                        self._keep(sid, raw)
                    except Exception:  # noqa: BLE001 - a preview is never worth failing the update
                        traceback.print_exc()
                finally:
                    self.staging = self.staged = None
            del raw

    def _extract_once(self, run: Any) -> Any:
        """`PdfWorker.run`, except that a PDF being indexed is extracted once for the index and its previews together."""
        def once(fn: Any, *args: Any, **kwargs: Any) -> Any:
            if not args or self.staging is None or args[0] is not self.staging:
                return run(fn, *args, **kwargs)
            if self.staged is None or self.staged[0] is not fn:
                self.staged = fn, run(fn, *args, **kwargs)
            return self.staged[1]
        return once

    def _keep(self, sid: str, raw: bytes) -> None:
        """Keep of a file that was just indexed what its bundle will need."""
        from .tensions import MAX_INLINE_DOCS

        if self.docs is not None and len(self.docs.keys() | self.texts.keys() | {sid}) > MAX_INLINE_DOCS:
            self.docs, self.texts = None, {}
        elif self.docs is not None:
            kind, size, text = atlas.chunk.container_kind(sid), len(raw), None
            if kind in ("pdf", "xlsx"):  # only its text is searched; of a Word file the tracked changes too
                size = 0
            if kind and size <= self.room:
                with contextlib.suppress(ValueError, RuntimeError):  # encrypted, damaged, or no extractor is installed
                    text = _extract(sid, raw)  # of a PDF, what was just made of it for the index
                    size += sum(len(part.utf8_bytes) for part in text.segments)
            if size <= self.room:  # else quiet time searches it
                self.room -= size
                if kind not in ("pdf", "xlsx"):
                    self.docs[sid] = raw
                if text is not None:
                    self.texts[sid] = text
        if self.atlas is None and atlas.chunk.container_kind(sid) is None:
            self.first_bytes += len(raw)
            if self.first_bytes > FIRST_PREVIEW_BYTES:  # a large first index answers sooner: quiet time adds these previews
                self._count_lines(sid, raw)
                return
        self._preview(sid, raw)

    def _count_lines(self, sid: str, raw: bytes) -> str:
        sha = hashlib.sha256(raw).hexdigest()
        if atlas.chunk.container_kind(sid) is None:
            self.line_counts[sid, sha] = raw.count(b"\n") + (not raw.endswith(b"\n"))
        return sha

    def _cache_code(self, sid: str, raw: bytes, sha: str, clean: str) -> None:
        if len(raw) > 262_144 or Path(sid).suffix.lower() not in _CODE_SUFFIXES \
                or not clean or any(passed != "1" for passed in clean):
            return
        try:
            raw.decode("utf-8")
        except UnicodeDecodeError:
            return
        self.code_bytes[sid] = (sha, raw)
        self.code_bytes.move_to_end(sid)
        while len(self.code_bytes) > 1_024 or sum(len(raw) for _, raw in self.code_bytes.values()) > 16 * 1024 * 1024:
            self.code_bytes.popitem(last=False)

    def _code_cache(self, pin: Any) -> Mapping[str, tuple[str, bytes]]:
        alive = collections.OrderedDict((sid, entry) for sid, entry in self.code_bytes.items() if (
            pin.source_obs.get(sid) or {}).get("content_sha256") == entry[0])
        self.code_bytes = alive
        return MappingProxyType(dict(alive))

    def _preview(self, sid: str, raw: bytes) -> None:
        """Cut the file as the engine does and keep a safe excerpt of each unit; `_table` matches them by digest. When a guard
        fails nothing is kept: the file counts as not read yet, so nothing in it is shown or certified, and it is tried again."""
        from . import _open_guard

        c, segments, withheld = atlas.chunk, None, None
        if atlas.snapshot.is_withheld_path(sid) or _open_guard.is_secret_path(sid):
            return
        sizes = {k: getattr(self.atlas.snapshot, k) if self.atlas else atlas.snapshot._CHUNK_CONFIG_DEFAULTS[k]
                 for k in ("min_bytes", "max_bytes", "overlap_bytes")}
        sha = self._count_lines(sid, raw)
        if (kind := c.container_kind(sid)) and self.policy:
            try:
                if (text := self.texts.get(sid)) is None or text.file_sha256 != sha:
                    text = _extract(sid, raw)
                units, segments = c.chunk_derived(sid, text, **sizes), text.segments
            except (atlas.extract.ContainerExtractionError, atlas.extract.ExtractorUnavailableError):
                units, segments = [], ()  # the index has no passage of it either
        else:
            units = c.chunk_bytes(sid, raw, **sizes)
        document = _open_guard.guard_document(raw, source_id=sid, segments=segments)
        if kind == "docx" and units and segments is not None:
            withheld = sorted(document.withheld)
        rule = None if kind == "xlsx" else _FIRST_LINE if kind else _TITLE if modality_of(sid) == "text" else None
        title, shown, clean, failed = _open_guard.guard_previews(document, units, source_id=sid, title_rule=rule,
                                                                 preview_chars=PREVIEW_CHARS, scope_chars=SCOPE_CHARS)
        if failed:
            self.unjudged.add(sid)
            return
        self.unjudged.discard(sid)
        self.fresh[sid] = sha, title, list(zip((u.sha256 for u in units), shown, strict=True)), withheld, clean
        self._cache_code(sid, raw, sha, clean)

    def _sync(self, stats: dict[str, tuple[int, int]], failed: list[str], only: set[str], tried: set[str]) -> None:
        census = {} if self.atlas is None else self.atlas.snapshot.source_census
        with atlas.ram_guard.timing_stage("source_hash_scan", sources=len(only)):
            scan = self._scan(stats, only, census)
        # A file that moved while it was read keeps its indexed version. It is retried at once, then at every check.
        # So does an indexed file that only looked binary or too large meanwhile; one left out by policy was never read.
        refused = [s for s in scan.excluded if s in census and (self.policy or atlas.chunk.container_kind(s) is None)]
        unread = {s for s in (*dict(scan.sources), *scan.empty, *refused) if self._stat(s) != stats[s]}
        unread |= {s for s, _ in scan.errors}
        payloads = self._payloads(scan, stats, unread)  # adds the containers it could not read whole
        self.first_bytes = 0
        if self.atlas is None:  # the stored graph and sub-spans serve no route used here
            built = atlas.Atlas(atlas.AtlasSnapshot.build_from_sources(
                payloads, self.encoder, empty_sources=[s for s in scan.empty if s not in unread],
                include_containers=self.policy, max_degree=0, max_subspans=1), self.encoder)
            self._await_model()
            built.save(self.index, expected_manifest_token=atlas.engine._ABSENT_MANIFEST_TOKEN, before_replace=self._promise(built),
                       lexical_cache=False)  # `_keep_lexicon` does, once all that was built is let go
            self.atlas, self.built = built, True
            self._committed()
        else:
            snap = self.atlas.snapshot
            gone = (active := snap.active_source_ids()) - stats.keys() | active & set(scan.excluded)
            gone -= atlas.__main__._error_protected(gone, [*failed, *unread])
            empty = [s for s in scan.empty if s not in unread and (
                snap.source_to_units.get(s) or census.get(s, {}).get("byte_len") != 0)]
            if gone or empty or scan.sources or scan.deferred or self.policy != snap.include_containers:
                report = self.atlas.maintain(  # the first files of an empty index start its word statistics afresh
                    add_or_edit_sources=payloads, withdraw_sources=sorted(gone), empty_sources=empty, persist_dir=self.index,
                    rotate_epoch=not any(snap.source_to_units.values()), include_containers=self.policy)
                if Generation.of(self.atlas.head().payload) != self.steps[-1].generation:
                    self._committed()
                if report.recommend_rotate:
                    self.atlas.maintain(rotate_epoch=True, persist_dir=self.index)
                    self._committed()
        self.stats, self.retry = stats, self.retry | unread
        if self.retry - tried:
            self.wake.set()

    def _unread_media(self, stats: Mapping[str, Any], store: MediaObservationStore | None) -> dict[str, int]:
        """How many images, sound and video files there are of which nothing was read, by kind."""
        read = {r["source_id"] for r in store.observations.values() if _was_read(r)} if store else ()
        return dict(collections.Counter(m for s in stats if (m := modality_of(s)) in ("image", "audio", "video") and s not in read))

    def _coverage(self, census: Mapping[str, Any], stats: Mapping[str, Any], store: MediaObservationStore | None) -> dict[str, Any]:
        derived = [e for e in census.values() if e.get("kind") == "derived"]
        off = 0 if self.policy else sum(atlas.chunk.container_kind(s) is not None for s in stats)
        from ._open_guard import is_secret_path

        c = atlas.chunk
        large = sorted(s for s, (_, size) in stats.items() if modality_of(s) not in ("image", "audio", "video") and size > (
            MAX_TEXT_BYTES if c.container_kind(s) is None else c._MAX_CONTAINER_BYTES if self.policy else size))
        named = (s for s in large if not is_secret_path(s) and not atlas.snapshot.is_withheld_path(s))
        kinds = "PDF, Word and Excel" if off and any(c.container_kind(s) == "xlsx" for s in stats) else "PDF and Word"
        switch = [f"{kinds} files are switched off here. To add them: `atlas stop`, then `atlas start --containers`."]
        more = {"unextractable_documents": sum(e["container_status"] not in ("ok", "empty_container") for e in derived),
                "unreadable_files": len(self.retry), **self.skipped, "oversized_files_skipped": len(large),
                "oversized_samples": list(itertools.islice(named, MAX_SAMPLES)), "notices": self.notices + self.ignore_notices + switch * bool(off),
                "media_not_indexed": self._unread_media(stats, store)}
        return {**{name: sum(e.get(name) or 0 for e in derived) for name in ("uncovered_pages", "ocr_candidates")},
                "legacy_containers_disabled": off, **{k: v for k, v in more.items() if v}}

    def _table(self, known: PreviewTable, generation: Generation, pin: Any) -> PreviewTable:
        """The previews of `pin`: those `known` has of the same units, and those of files read since. Names the rest."""
        from ._open_guard import is_secret_path

        table, units, self.unread = PreviewTable(generation), pin._generation.source_to_units, []
        for sid, e in pin.source_obs.items():
            if not (uids := units.get(sid)):
                continue
            same = [e["content_sha256"], e.get("extractor_spec_sha256", ""), int(uids[0])]
            if (entry := known.sources.get(sid)) and entry[:3] == same and len(entry[4]) == len(uids):
                table.sources[sid] = entry
                continue
            sha, title, cut, withheld, clean = self.fresh.get(sid, ("", "", (), None, ""))
            if sha == same[0] and [d.encode() for d, _ in cut] == pin.p_sha[uids].tolist():
                table.sources[sid] = [*same, title, [text for _, text in cut], self.line_counts.get((sid, sha)), withheld,
                                      clean]
            elif not atlas.snapshot.is_withheld_path(sid) and not is_secret_path(sid):
                self.unread.append(sid)
        self.unjudged.intersection_update(self.unread)
        self.line_counts.update({(sid, e[0]): e[5] for sid, e in table.sources.items() if e[5] is not None})
        self.line_counts = {(s, sha): n for (s, sha), n in self.line_counts.items() if (e := pin.source_obs.get(s)) and e[
            "content_sha256"] == sha}  # only of the files being served
        self.code_wanted = [sid for sid, entry in table.sources.items() if sid not in self.code_bytes
                            and Path(sid).suffix.lower() in _CODE_SUFFIXES and entry[7] and all(passed == "1" for passed in entry[7])][:16]
        return table

    def _shown(self, table: PreviewTable, pin: Any) -> dict[str, Any]:
        from ._open_guard import is_secret_path

        units, sources = pin._generation.source_to_units, table.sources
        return {"line_counts": self.line_counts, "code_bytes": self._code_cache(pin),
                "deferred_previews": frozenset(s for s in self.unread if s not in self.unjudged
                                               and atlas.chunk.container_kind(s) is None and not is_secret_path(s)
                                               and not atlas.snapshot.is_withheld_path(s)),
                "clean_units": frozenset(int(u) for sid, entry in sources.items() if not is_secret_path(sid)
                                         and not atlas.snapshot.is_withheld_path(sid)
                                         for u, passed in zip(units[sid], entry[7]) if passed == "1"),
                "withheld": {sid: frozenset(entry[6]) for sid, entry in sources.items() if entry[6] is not None},
                "previews": {int(u): text for sid, entry in sources.items() for u, text in zip(units[sid], entry[4])},
                "scopes": {sid: sources[sid][3] if sid in sources and sources[sid][3] else _path_scope(sid)
                           for sid in pin.source_obs if sid in sources or not atlas.snapshot.is_withheld_path(sid)}}

    def _tensions(self, store: TensionStore, generation: Generation, before: Mapping[str, Any],
                  census: Mapping[str, Any]) -> TensionStore:
        """`store` moved to `generation`: edges of changed files go, and a few changed files are searched at once."""
        try:
            changed, removed = _changed(before, census)
            store.update_incremental(self.docs or {}, removed, _active(census), changed_sources=changed,
                                     extracted_text=self.texts, generation=generation)
            return store
        except Exception:  # noqa: BLE001 - the edit is published without them; quiet time finds them again
            from .tensions import TensionStore

            traceback.print_exc()
            return TensionStore(generation)

    def _step_details(self, was: _Step, now: _Step, pin: Any) -> dict[str, Any]:
        """The pointer ids a step retired and made current, and the changed pages, paragraphs or rows of documents, for what can
        still be looked up: the noted step, the bundle being replaced and the generation about to be served. A pointer opens only
        with the cursor being served, so those of an edit that a rotation followed are the ones that hold after the rotation."""
        from .tensions import MAX_INLINE_DOCS

        from_, before, after, old = was.generation, was.census, now.census, self.bundle
        changed, removed = _changed(before, after)
        if len(changed) + len(removed) > MAX_INLINE_DOCS:
            return {}

        def units(source: Any, sid: str) -> list[int]:
            return [int(u) for u in source._generation.source_to_units.get(sid, ())]

        def ids_for(uids: Sequence[int] | None, generation: Generation) -> Any:
            return [make_ptr_id(generation.cursor, u) for u in uids] if uids is not None and len(uids) <= MAX_LOCATORS else "unknown"

        def parts(source: Any, sid: str) -> frozenset[tuple[str, int, str]] | None:
            uids = units(source, sid)
            return (frozenset((str(p.locator), int(p.utf8_start), str(p.derived_span_sha256)) for u in uids for p in (source.pointers[u],))
                    if len(uids) <= MAX_LOCATORS else None)

        def diff_locators(prev_p: frozenset[tuple[str, int, str]] | None, curr_p: frozenset[tuple[str, int, str]] | None) -> Any:
            if prev_p is None or curr_p is None:
                return "unknown"
            found = sorted({p[0] for p in prev_p ^ curr_p}, key=lambda at: atlas.extract.locator_place(at)[1])
            return found if 0 < len(found) <= MAX_LOCATORS else "unknown"

        final = {s for s in changed if pin.source_obs.get(s) == after[s]}  # not changed again by a later step
        served = Generation.of(pin)
        more: dict[str, Any] = {"current_ptr_ids": {s: ids_for(units(pin, s), served) for s in final}}
        same_old = old is not None and old.generation == from_
        if was.units is not None or same_old:
            old_uids = (lambda s: was.units.get(s)) if was.units is not None else (lambda s: units(old.pin, s))
            more["retired_ptr_ids"] = {s: ids_for(old_uids(s), from_) for s in (*changed, *removed) if s in before}
        documents = [s for s in changed if after[s].get("kind") == "derived" and before.get(s, {}).get("kind") == "derived"]
        if documents or was.derived_parts is not None or same_old:
            old_parts = (lambda s: was.derived_parts.get(s)) if was.derived_parts is not None else (
                (lambda s: parts(old.pin, s)) if same_old else (lambda _s: None))
            new_parts = (lambda s: now.derived_parts.get(s)) if now.derived_parts is not None else (
                lambda s: parts(pin, s) if s in final else None)
            more["changed_locators"] = {s: diff_locators(old_parts(s), new_parts(s)) for s in documents}
        return more

    def _publish(self, stats: Mapping[str, Any]) -> None:
        """Make the engine's committed generation visible, after the traces and history of every step to it are on disk."""
        from .tensions import TensionStore

        head, old = self.atlas.head(), self.bundle
        pin, census = head.payload, head.payload.source_obs
        if old is not None and old.pin is pin:
            coverage = self._coverage(census, stats, old.media_obs)
            with self.fence:
                if coverage != self.bundle.coverage:
                    self.bundle = self.bundle._replace(coverage=coverage)
            return
        self._note()
        attached = old is None and len(self.steps) == 1  # an index that was there, and nothing has changed since
        first, generation, reader = self.steps[0].generation, self.steps[-1].generation, copy.copy(self.atlas)
        reader._publication = atlas.custody.Publication(head)  # it never sees the writer's next generation
        reader.snapshot = pin._generation  # nor keeps alive what the writer decodes in its own snapshot
        with atlas.ram_guard.timing_stage("cartography", sources=len(pin.source_obs), units=pin.n_active):
            atlas.engine._ensure_cartography(pin)
        lexical = reader._bm25_for(pin)
        with atlas.ram_guard.timing_stage("path_index", sources=len(pin.source_obs), units=pin.n_active):
            lexical._ensure_path_index(pin)
        full = not self.read_only  # an encoder that is not loaded leaves only word search
        backend = AtlasBackend(reader, evidence_set=True, lexical_only=not full, hybrid_bm25=full, folder_diversity=full,
                               fusion_mode="bounded_rrf" if full else "tail_lift")
        bridges = None if not full else AtlasBackend(reader, hybrid_bm25=True, lazy_anchors=True)
        digest = hashlib.sha256(f"containers={self.policy}".encode()).hexdigest()  # a new policy clears old traces
        modalities = dict(collections.Counter(modality_of(s) for s, safe in zip(pin._src_names, pin._src_safe_mask) if safe))
        cur_uid_epoch = int(getattr(pin._generation, "uid_epoch", 0))
        uid_jumped = old is not None and (
            cur_uid_epoch != int(getattr(old.pin._generation, "uid_epoch", 0))
            or any(now.uid_epoch != was.uid_epoch for was, now in itertools.pairwise(self.steps))
        )
        # On startup (or if an external writer bypassed daemon.lock and left a pending recovery record),
        # finish recoverable sidecar migration while holding daemon.lock before reading sidecars.
        mig_report: dict[str, Any] | None = None
        if (old is None or uid_jumped) and not self.read_only and (self.index / atlas.snapshot.COMPACTION_MIGRATION_FILENAME).is_file():
            mig_report = atlas.snapshot.AtlasSnapshot._recover_compaction_migration_locked(
                self.index, snapshot=pin._generation,
            )
            if mig_report.get("status") == "failed_closed":
                self.notices = [*self.notices, f"Compaction migration failed closed: {mig_report.get('reason', 'unknown')}"]
        # When `uid_epoch` changed, NEVER carry stale in-memory sidecars forward (they hold old numeric
        # UIDs and would overwrite migrated disk sidecars). Reload strictly from disk at `generation`.
        load_fresh = old is None or uid_jumped
        sidecar_gen = first if old is None else generation
        with atlas.ram_guard.timing_stage("sidecar_load"):
            tensions = TensionStore.load(self.index, sidecar_gen) if load_fresh else copy.deepcopy(old.tensions)
            known = PreviewTable.load(self.index, sidecar_gen) if load_fresh else self.table
        loaded = {"tensions": tensions.load_status, "previews": known.load_status}
        with atlas.ram_guard.timing_stage("sidecar_reconcile"):
            tensions, table = self._tensions(tensions, generation, self.steps[0].census, census), self._table(known, generation, pin)
        shown = self._shown(table, pin)
        with atlas.ram_guard.timing_stage("sidecar_load"):
            media, store = (
                MediaCensus.load(self.index, sidecar_gen),
                MediaObservationStore.load(self.index, sidecar_gen),
            ) if load_fresh else (old.media_census, old.media_obs)
        loaded |= {"media_census": media.load_status, "media_obs": store.load_status}
        followed = store.video_temporal_progress
        with atlas.ram_guard.timing_stage("sidecar_reconcile"):
            media, store = self._moved_media(media, store, generation, census, stats, self.retry)
        if store.video_temporal_progress != followed:  # files may have lost their last reference
            self._look_after_shards()
        coverage = self._coverage(census, stats, store)
        details: list[dict[str, Any]] = []
        for was, now in itertools.pairwise(self.steps):
            try:
                details.append(self._step_details(was, now, pin))
            except Exception:  # noqa: BLE001 - the step is recorded with "unknown" details
                traceback.print_exc()
                details.append({})
        with self.fence:
            for sidecar in (tensions, table, media, store):
                if uid_jumped and sidecar.load_status != "ok":
                    continue  # never overwrite an unmigrated/newer disk sidecar with stale/empty state
                if not attached or not (known.load_status == "ok" and table.sources == known.sources if sidecar is table
                                        else sidecar.is_saved()):
                    self._save_optional(sidecar)
            # Only now: saving may have shed what a record cites. A file of another size is another file, also before it is digested.
            same = media_obs.media_alive(media, store)
            alive = lambda k: same(k) and stats.get(k[0], (0, None))[1] == media.sources[k[0]].byte_len
            if load_fresh:  # a file that is damaged or belongs to another generation loads empty
                with atlas.ram_guard.timing_stage("sidecar_load"):
                    traces = TraceStore.load(self.index, sidecar_gen, policy_digest=digest)
                    journal = ChangeJournal.load(self.index, sidecar_gen)
                self.sidecars = {"traces": traces.load_status, "journal": journal.load_status, **loaded}
                if mig_report is not None:
                    self.sidecars["compaction_migration"] = mig_report["status"]
                if journal.load_status != "ok" and not self.built:
                    journal.record_gap(sidecar_gen)
            else:
                traces, journal = copy.deepcopy((self.bundle.traces, self.bundle.journal))
                if generation == self.replacement and not journal.transitions:  # nothing has changed since the first index
                    journal = ChangeJournal(generation)
                traces.flush_coaccess(old.generation, old.pin.source_obs)  # it names sources of the old generation
            if uid_jumped:
                # Disk sidecars for the new uid_epoch were loaded above (or failed closed empty).
                # Reconcile media endpoints only; never rewrite stale numeric UIDs.
                traces.on_corpus_delta(generation, census, policy_digest=digest, active_unit_ids=self.steps[-1].active, media_alive=alive)
            else:
                for (was, now), more in zip(itertools.pairwise(self.steps), details):
                    report = traces.on_corpus_delta(now.generation, now.census, policy_digest=digest, active_unit_ids=now.active, media_alive=alive)
                    journal.record_transition(now.generation, was.census, now.census, report, **more)
                # Without any step too: what was read of media may be lost although the index is the same as when it was saved.
                traces.on_corpus_delta(generation, census, policy_digest=digest, active_unit_ids=self.steps[-1].active, media_alive=alive)
            with atlas.ram_guard.timing_stage("sidecar_save"):
                for sidecar in (traces, journal):
                    if uid_jumped and sidecar.load_status != "ok":
                        continue  # preserve disk sidecars when reload failed closed after a uid_epoch jump
                    if not attached or not sidecar.is_saved():
                        sidecar.save(self.index)
                self._traces_dirty = False
            net = journal.query_since()["summary"] or {"added": (), "modified": ()}
            changed = frozenset([*net["added"], *(m["source_id"] for m in net["modified"])])
            self.opens = {}
            self.excerpts.clear()
            self.bundle = Bundle(pin, generation.cursor, traces, journal, coverage, modalities, changed, backend, bridges,
                                 generation, tensions, **shown, encoder_mode=self.encoder_mode, encoder_reason=self.encoder_reason,
                                 media_census=media, media_obs=store, nli_enabled=self.nli_enabled)
        if old is None or old.generation != generation:  # all commits since the last publication, however many
            self.latest = frozenset(_changed(self.steps[0].census, census)[0])
        self.table, self.fresh, self.docs, self.texts, self.room = table, {}, {}, {}, MAX_INLINE_BYTES
        self.page_sigs = {s: sigs for s, sigs in self.page_sigs.items() if media.is_active(*s[:3])}
        self.media_tries = collections.Counter({task: n for task, n in self.media_tries.items() if media.is_active(*task[0][:3])})
        self.media_waits = {s: wait for s, wait in self.media_waits.items() if media.is_active(*s[:3])}
        self.steps = [self.steps[-1]._replace(units=None, derived_parts=None)]
        del old
        if not attached:  # what was served before, and all that made this, is let go at once
            gc.collect()

    def keep_excerpts(self, cursor: str, made: Mapping[tuple[Any, ...], str]) -> None:
        """Keep excerpts of files in which nothing is protected, unless another generation is served by now. While one is being
        published nothing is kept: no search waits for that."""
        if made and self.fence.acquire(blocking=False):
            try:
                if self.bundle is not None and self.bundle.cursor == cursor:
                    for key, excerpt in made.items():
                        self.excerpts.put(key, excerpt)
            finally:
                self.fence.release()

    def _save_optional(self, store: _Sidecar) -> None:
        """Save what quiet time can rebuild. If that fails the old file stays, and does not fit any later generation."""
        try:
            with atlas.ram_guard.timing_stage("sidecar_save"):
                store.save(self.index)
        except Exception:  # noqa: BLE001 - whatever it was, what is served must not fall behind what was saved before it
            traceback.print_exc()

    def _look(self) -> tuple[dict[str, tuple[int, int]], list[str]]:
        """The size and time of every file to index, and the folders and files that could not be examined."""
        failed: list[str] = []
        stats: dict[str, tuple[int, int]] = {}
        timing = None
        if given := os.environ.get(atlas.ram_guard.TIMING_ENV):
            with contextlib.suppress(OSError, RuntimeError, ValueError):
                candidate = Path(given).resolve()
                if candidate != self.root.resolve() and not candidate.is_dir() and atlas.chunk._within(candidate, self.root):
                    timing = candidate
        excludes = (self.index, *((timing,) if timing is not None else ()))
        policy = atlas.chunk._ScanPolicy(self.root, ignore_dirs=atlas.chunk.DEFAULT_EXCLUDE_DIRS, exclude_paths=excludes)
        note = lambda exc, path: failed.append(os.path.relpath(path, self.root).replace(os.sep, "/"))
        excluded, ignored, folders, self.skipped_rules = policy.excluded, 0, 0, policy.skipped_lines

        def counting(parts: tuple[str, ...], is_dir: bool, stack: Any) -> bool:
            nonlocal ignored, folders
            instrumentation = (timing is not None and not is_dir and parts[-1].lower() == timing.name.lower()
                               and self.root.joinpath(*parts).resolve() == timing)
            out = instrumentation or excluded(parts, is_dir, stack)
            if out and not instrumentation and stack and not excluded(parts, is_dir, ()):  # only .gitignore leaves it out
                ignored, folders = ignored + 1, folders + is_dir
            return out

        policy.excluded = counting  # an ignored folder counts once: what is in it is not looked at
        with atlas.ram_guard.timing_stage("folder_walk"):
            for sid, _, seen in atlas.chunk._walk_policy_stats(policy, self.root, note):
                stats[sid] = seen
        unseen = atlas.__main__._error_protected(self.stats.keys() - stats.keys(), failed)
        stats.update({s: self.stats[s] for s in unseen})  # what could not be examined is not a deletion
        self.looked = time.monotonic()
        self.skipped = {"gitignored_files_skipped": ignored, "gitignored_skipped_incomplete": folders > 0}
        self.ignore_notices = _rule_notices(policy.skipped_lines)
        return stats, failed

    def _stand_aside(self) -> None:
        """Leave the processor to the calls being answered, for `FG_HOLD_S` in all until `_quiet` begins its next round. What
        they ask of the writer is done meanwhile, and whoever waits for a check of the folder, or for the end, waits no
        longer for this."""
        began, before = time.monotonic(), self._stood_aside_s
        while (self._fg_active and (left := self.FG_HOLD_S - self._stood_aside_s) > 0
               and not (self.stopping.is_set() or self.pending or len(self.retry) > self.asked)):
            self._serve(min(left, 0.01))
            self._stood_aside_s = before + time.monotonic() - began

    def _give_way(self) -> None:
        """End quiet work that has no result yet when the daemon is stopping, somebody waits for a check of the folder or,
        looking as often as usual, a file changed. What other threads asked for meanwhile is done first."""
        self._stand_aside()
        self._serve_all()
        if self.stopping.is_set() or self.pending or len(self.retry) > self.asked:  # or a tool just saw a file differ from the index
            raise InterruptedError("something is waiting")
        if time.monotonic() - self.looked > self.poll_s and self._look()[0] != self.stats:
            self.wake.set()
            raise InterruptedError("the folder changed")

    def _tick(self, full: bool) -> bool:
        """One check of the folder. True when a file had changed."""
        if not (self.index / "daemon.json").exists():
            self.stop()  # the index folder was removed: nothing left to serve
            return False
        if self.encoder is None:
            self._open_index()
            full = True  # nothing is known of an index that was just opened
        stats, failed = self._look()
        # Size and time do not tell every manifest from another, so its bytes are compared too, as often as those of all files.
        if self.atlas is not None and (self.manifest_stat != (now := self._stat(self.index / "manifest.json")) or full and
                                       self._manifest_sha256() not in (None, Generation.of(self.atlas.snapshot).manifest_sha256)):
            if self.atlas.refresh(self.index, allow_epoch_jump=True, allow_lineage_reset=True):
                self.ready.clear()  # another process saved the index: nobody is answered until it matches the folder
                self._cancel_scoring()
            self._note()
            self.manifest_stat, full = now, True
        diff = {s for s, st in stats.items() if self.stats.get(s) != st} | self.stats.keys() - stats.keys()
        for sid in [s for s, seen in self.media_seen.items() if s in self.retry or s not in stats or full and not seen[1]]:
            del self.media_seen[sid]  # digested again
        self.media_owed = self.media_owed or full  # an edit may show in neither size nor time
        if self.media_owed and time.monotonic() >= self.media_rest:  # a full check during the rest is made up for after it
            self.media_again, self.media_owed = set(self.media_seen), False
        tried, self.retry = self.retry, set(failed)  # a failed sync is followed by a full one: nothing is forgotten
        if not self.read_only and (full or diff or tried):
            self.state = "syncing" if self.bundle else "indexing"
            if diff:
                self._cancel_scoring()
                if self.encoding and diff & self.encoding.census.keys():
                    self._cancel_encoding()
            self._sync(stats, failed, set(stats) if full or self.atlas is None else (diff | tried) & stats.keys(), tried)
        if not self.mapped and not self._reopen():
            self.ready.clear()  # nobody is answered until the check that follows at once matches it to the folder
            self.manifest_stat = None
            self.wake.set()
            return True
        first = self.bundle is None
        with atlas.ram_guard.timing_stage("publication"):
            self._publish(stats)
        self.stats, self.detail, self.last_sync = stats, "", time.strftime(UTC, time.gmtime())
        self.state = "read_only" if self.read_only else "watching"
        self.ready.set()
        if first:
            self.encode_after = max(self.encode_after, time.monotonic() + self.ENCODE_START_DELAY_S)
        self._timing_once("ready", sources=len(stats), units=len(self.bundle.pin.active_ids))
        self._warm_up()
        if not self.read_only:
            try:
                self._list_media(INLINE_MEDIA_BYTES)
            except Exception:  # noqa: BLE001 - quiet time tries again
                traceback.print_exc()
        return bool(diff)

    def _quiet(self) -> None:
        """Upkeep after a check that found no change. Each step does nothing unless it is due, and works on copies: it
        takes the lock only to compare the generation and publish. Failing or being interrupted costs only its result."""
        self.asked, self._stood_aside_s = len(self.retry), 0.0
        self._stand_aside()
        if self.last_quiet is None or time.monotonic() - self.last_quiet > QUIET_EVERY_S:
            self._fade()
        for step in (self._keep_lexicon, self._merge_scores, self._merge_media, self._judge_again, self._backfill,
                     self._refill_code, self._reconcile, self._list_media, self._keep_secrets, self._sweep_shards, self._start_worker):
            try:
                self._stand_aside()
                step()
            except InterruptedError:
                return  # stopping, or a file changed: what was not finished is still due
            except Exception:  # noqa: BLE001 - enrichment is optional
                traceback.print_exc()

    def _enrich(self, seen: Bundle, store: _Sidecar, **fields: Any) -> bool:
        """Publish `fields`, worked out from `seen`, in the latest bundle, if that still serves the very same files."""
        with self.fence:
            now = self.bundle
            if (now.generation != seen.generation or _active(now.pin.source_obs) != _active(seen.pin.source_obs)
                    or now.tensions.policy_version != seen.tensions.policy_version):
                print("atlas: the index changed meanwhile; a quiet-time result was discarded", file=sys.stderr)
                return False
            self._save_optional(store)
            self.bundle = now._replace(**fields)
            return True

    def _keep_lexicon(self) -> None:
        """Leave the word index that this generation had to build beside it, so that the next start need not."""
        seen = self.bundle
        if self.lexicon_kept != seen.generation:
            self.lexicon_kept = seen.generation  # tried once: without it the next start only takes longer
            atlas.engine.save_lexical_cache(seen.pin, seen.backend.atlas._bm25_for(seen.pin))

    def _judge_again(self) -> None:
        """Have the workbooks read again that are not indexed because the guard failed on them: that may pass while nothing in
        the files changes. It is tried after ever longer rests, and a failure that repeats publishes nothing."""
        failed = {s for s, e in self.bundle.pin.source_obs.items() if e.get("container_status") == atlas.snapshot.GUARD_FAILED}
        if self.read_only or not (failed := failed & self.stats.keys()):
            self.guard_rest = self.guard_after = 0.0
        elif time.monotonic() >= self.guard_after:
            self.guard_rest = min(max(2 * self.guard_rest, self.poll_s), MAX_JUDGE_REST_S)
            self.guard_after = time.monotonic() + self.guard_rest
            self.retry |= failed
            self.wake.set()

    def _backfill(self) -> None:
        """Read the files whose previews are missing: those of an index that some other command built. Once per generation,
        except those on which a guard failed: that may pass, so they are read again, after ever longer rests."""
        seen = self.bundle
        if again := self.backfilled == seen.generation:
            due = [s for s in self.unread if s in self.unjudged] if time.monotonic() >= self.judge_after else []
        else:
            due, self.judge_rest = self.unread, 0.0
        if not due:
            return
        files = _Files(self, due)
        for sid in files:
            if sid not in self.fresh:
                try:
                    self.staging = files[sid]
                    self._preview(sid, self.staging)
                except InterruptedError:
                    raise  # what was read so far is kept for the next bundle
                except Exception:  # noqa: BLE001 - unreadable, or no longer what was indexed
                    continue
                finally:
                    self.staging = self.staged = None
        self.judge_rest = min(max(2 * self.judge_rest, self.poll_s), MAX_JUDGE_REST_S)
        self.judge_after = time.monotonic() + self.judge_rest
        if again and not self.fresh:
            return  # they failed again, and there is nothing new to publish
        table = self._table(self.table, seen.generation, seen.pin)
        self.backfilled = seen.generation
        if self._enrich(seen, table, **self._shown(table, seen.pin)):
            self.table, self.fresh = table, {}

    def _refill_code(self) -> None:
        seen, due = self.bundle, self.code_wanted[:4]
        if not due:
            return
        self.code_wanted = self.code_wanted[4:]
        files = _Files(self, due)
        for sid in files:
            expected = (seen.pin.source_obs.get(sid) or {}).get("content_sha256")
            raw = files[sid]
            if expected and hashlib.sha256(raw).hexdigest() == expected:
                self._preview(sid, raw)  # repeats both custody guards; no parsing or persistence
        self.fresh = {}
        self._enrich(seen, self.table, code_bytes=self._code_cache(seen.pin))

    def _reconcile(self) -> None:
        """Read every file again for the relationships that an edit elsewhere can change."""
        seen, began = self.bundle, time.monotonic()
        if not seen.tensions.needs_reconcile or began < self.rest_until:
            return
        census, tensions = seen.pin.source_obs, copy.deepcopy(seen.tensions)
        try:
            files = _Files(self, (s for s in census if atlas.chunk.container_kind(s) not in ("pdf", "xlsx")))
            tensions.reconcile_full(files, _active(census), generation=seen.generation, extracted_text=_Texts(self, census))
        finally:
            self.rest_until = time.monotonic() + REST * (time.monotonic() - began)
        self._enrich(seen, tensions, tensions=tensions)
        gc.collect()

    def _nli_spec(self) -> dict[str, Any] | None:
        """Which model the scoring process will find, by the bytes of its files; None if there is none that can be read, or if
        nobody asked for scores: then it is not looked for."""
        if not self.nli_enabled:
            return None
        try:
            model = nli_worker.find_model()
            return model and nli_worker.compute_nli_model_spec(model.onnx, model.tokenizer, labels=model.fields)
        except (OSError, ValueError, LookupError):
            return None

    def _cancel_scoring(self) -> None:
        """End the job whose files are being replaced, of either kind, without waiting for its process to be gone.
        `_merge_scores` or `_merge_media` collects it later: until its future is done, it holds the one slot there is."""
        if any(job is not None and not job[0].done() for job in (self.job, self.media_job)):
            self._worker_sup.cancel_and_reap(close=False, wait_s=0.0)

    def _endpoints(self, pin: Any, sources: Iterable[str]) -> dict[str, list[Any]]:
        return {s: [e["occurrence_id"], e["content_sha256"]] for s in sorted(sources) if (e := pin.source_obs.get(s))}

    def _release_worker(self, result: WorkerResult | None = None, *, keep_turn: bool = True) -> bool:
        """Release a finished worker's heavy slot, unless its process may still be alive. That a video is read for somebody meanwhile says
        nothing of this worker, whose result counts; but the next one then asks for its turn anew once that is over."""
        active = self._worker_sup.is_slot_occupied() or self._worker_sup.active_worker_pid() is not None
        with self._scheduler:
            if active:
                self._bg_unreaped = self._bg_worker_reserved = True
                self._scheduler.notify_all()
                return False
            live = self.encoding is not None and not self.encoding.over.is_set() and not self.encoding.cancelled.is_set()
            self._bg_unreaped = self._bg_worker_reserved = False
            self._bg_worker_wanted = keep_turn and live and not self._showing()
            self._bg_worker_woke = False
            self._scheduler.notify_all()
            return True

    def _rollback_worker(self) -> None:
        active = self._worker_sup.is_slot_occupied() or self._worker_sup.active_worker_pid() is not None
        with self._scheduler:
            if active:
                self._bg_unreaped = self._bg_worker_reserved = True
            else:
                self._bg_worker_reserved = False
            self._bg_worker_wanted = self._bg_worker_woke = False
            self._scheduler.notify_all()

    def _start_worker(self) -> None:
        """Give the free slot to one job, with one acknowledged encoding checkpoint between worker turns."""
        if (self._bg_unreaped or self.job is None and self.media_job is None
                and (self._worker_sup.is_slot_occupied() or self._worker_sup.active_worker_pid() is not None)):
            if not self._release_worker():
                return
        if self.job or self.media_job or self.read_only or self._is_warming():
            return
        seen = self.bundle
        kinds = [(self._start_scoring, True), (self._start_media, False)]  # and whose turn it is afterwards
        try:
            pending = {
                self._start_scoring: self.nli_enabled and not seen.tensions.needs_reconcile
                                     and self.pairs != (seen.generation, []) and nli_worker.find_model() is not None,
                self._start_media: self._media_task(seen) is not None,
            }
        except Exception:
            self._rollback_worker()
            raise
        if not any(pending.values()):
            self._release_worker(keep_turn=False)
            return
        with self._scheduler:
            running = self.encoding is not None and not self.encoding.over.is_set()
            live = running and not self.encoding.cancelled.is_set()
            if self._holds_back() or self._bg_worker_reserved or self._bg_unreaped or self._showing():
                return
            if live and self._encode_turn_seq <= self._last_worker_encode_seq:
                self._bg_worker_wanted = True  # encoding owes one turn before another worker may be reserved
                self._scheduler.notify_all()
                return
            if live and not self._bg_worker_wanted:
                self._last_worker_encode_seq = self._encode_turn_seq
                self._bg_worker_wanted, self._bg_worker_woke = True, False
                self._scheduler.notify_all()
                return
            if running and not self._encode_paused:
                return
            self._bg_worker_reserved = self._bg_worker_wanted = True
            if live:
                self._last_worker_encode_seq = self._encode_turn_seq
            self._scheduler.notify_all()
        launched = False
        try:
            for start, media_next in reversed(kinds) if self.media_turn else kinds:
                if not pending[start]:
                    continue
                begun = start()
                if begun is None:
                    return
                if begun:
                    self.media_turn = media_next
                    launched = True
                    return
        finally:
            if not launched:
                self._rollback_worker()

    @staticmethod
    def _refused(future: Future) -> bool:
        """Whether a job was turned away because the slot was taken: then it never ran, and nothing was used up."""
        return future.done() and future.result().status in ("busy", "closed")

    @staticmethod
    def _launch_failed(result: WorkerResult) -> bool:
        """Whether the worker never ran its payload, so the batch is not evidence of a payload crash."""
        return result.status == "start_failed"

    def _wake_when_done(self, future: Future[WorkerResult]) -> None:
        if future.result().status not in ("start_failed", "containment_error"):
            self.wake.set()

    def _start_scoring(self) -> bool | None:
        """Hand the next few similar pairs of passages to the scoring process, without waiting for it. False if there are
        none or it could not be started, None if it was turned away; pairs leave the queue only once a job has them."""
        if not self.nli_enabled:
            return False
        from .tensions import _Source

        seen = self.bundle
        if self.job or self.read_only or seen.tensions.needs_reconcile or self.pairs == (seen.generation, []):
            return False
        fresh = self.pairs[0] != seen.generation
        if fresh:
            if self.pairs[0] and self.pairs[0].lineage != seen.generation.lineage:  # its unit ids name other passages
                self.scored, self.below = set(), None
            self.pairs, self.score_fails = (seen.generation, []), 0  # looked for once, whatever comes of it
            self.turn = None, self.below
        if nli_worker.find_model() is None:
            return False
        active = _active(seen.pin.source_obs)
        if fresh:
            self.scored = {pair for pair in self.scored if all(u in seen.pin.active_set for u in pair)}
            found, self.turn = _similar_pairs(seen.pin, self.latest, self.scored, self.below)
            self.pairs = seen.generation, [*found]
            if not found:
                self._end_turn(())
        if not self.pairs[1] or (spec := self._nli_spec()) is None:
            return False
        todo, files, texts = self.pairs[1], _Files(self, active), _Texts(self, active)
        sources, batch, room, taken = {}, {}, BATCH_CHARS, 0
        while taken < len(todo) and len(batch) < BATCH_PAIRS:
            ends = []
            for p in (seen.pin.pointers[u] for u in todo[taken]):
                try:
                    if (source := sources.get(sid := p.source_id)) is None:
                        kind = atlas.chunk.container_kind(sid)
                        source = sources[sid] = _Source(sid, None if kind else files[sid], kind, texts[sid] if kind else None)
                    if source.sha256 == active.get(p.source_id) and (end := _passage(source, p)):
                        ends.append(end)
                except InterruptedError:
                    raise  # nothing was taken from the queue yet
                except (OSError, ValueError, LookupError, RuntimeError):  # unreadable now, or not text
                    pass
            if (size := sum(len(text) for _, text in ends)) > room:
                break
            pair, taken = todo[taken], taken + 1
            if len(ends) == 2:
                batch[f"p{len(batch)}"], room = (pair, ends), room - size
        if not batch:
            self._end_turn(todo[:taken])
            del todo[:taken]  # none of them can be scored
            return False
        custody = {"generation": list(seen.generation), "policy_version": seen.tensions.policy_version, "model_spec": spec,
                   "endpoint_shas": self._endpoints(seen.pin, {e["source_id"] for _, ends in batch.values() for e, _ in ends})}
        pairs = [{"edge_id": i, "premise": a[1], "hypothesis": b[1]} for i, (_, (a, b)) in batch.items()]
        try:
            atlas.ram_guard.admit_process_tree_rss(SCORE_ROOM, "scoring worker", extra_pids=self._worker_pids())
            future = self._worker_sup.try_start(NLI_MODULE, {"custody": custody, "pairs": pairs, "max_pairs": BATCH_PAIRS,
                                                             "clauses": True})  # whole passages, compared by their statements
            if self._refused(future):
                return None
            begun = not future.done() or (result := future.result()).status != "start_failed"
        except Exception as exc:  # noqa: BLE001 - it could not even be tried
            begun, result = False, WorkerResult(False, "failed", error=f"{type(exc).__name__}: {exc}")
        if not begun:  # the pairs stay for the next check of the folder; meanwhile media may have the slot
            print(f"atlas: scoring could not be started: {result.error}", file=sys.stderr)
            return False
        given = {pair for pair, _ in batch.values()}  # their turn ends when their scores are accepted
        self._end_turn([pair for pair in todo[:taken] if pair not in given])
        del todo[:taken]
        self.job = future, custody, batch
        future.add_done_callback(self._wake_when_done)
        return True

    def _end_turn(self, pairs: Collection[tuple[int, int]]) -> None:
        """`pairs` are done with. If the one whose turn it was is among them, or there was none, the next older passage follows."""
        pair, below = self.turn
        if pair is None or pair in pairs:
            self.turn, self.below = (None, below), below

    def _merge_scores(self) -> None:
        """Add the finished job's scores as candidates, if everything it was given is still what is being served and the
        model that gave them is, by its bytes, the one it was given and the one that is there now."""
        if self.job is None or not self.job[0].done():
            return
        (future, custody, batch), self.job = self.job, None
        result, spec = future.result(), custody["model_spec"]
        released = self._release_worker(result)
        if not released or result.status == "unreaped":
            return
        answer = result.payload or {}
        launch_failed = self._launch_failed(result)
        uncontained = result.status == "containment_error"
        # A launch or containment failure says nothing about the payload: its batch stays queued and its crashes stay counted.
        if launch_failed or uncontained or result.status in ("cancelled", "busy"):
            self.pairs[1][:0] = [pair for pair, _ in batch.values()]
            return
        self.score_fails = self.score_fails + 1 if result.status == "failed" else 0
        if 0 < self.score_fails < SCORE_TRIES:
            self.pairs[1][:0] = [pair for pair, _ in batch.values()]
            return
        if self.score_fails >= SCORE_TRIES:
            self.score_fails = 0  # this batch is given up; the next one starts afresh
        if not result.ok or answer.get("status") != "ok" or answer.get("custody") != custody:
            print(f"atlas: scoring gave no result: {result.status} {answer.get('status')} {result.error}", file=sys.stderr)
            if "unavailable" == answer.get("status"):
                self.pairs = self.pairs[0], []  # the next job of this generation would fare no better
            return
        rows = [{**row, "src": _statement(*ends[0], row["premise_span"]), "dst": _statement(*ends[1], row["hypothesis_span"])}
                for row in answer["results"] if max(row["nli_contra"], row["nli_entail"]) >= MIN_SCORE  # else unrelated
                for _, ends in [batch[row["edge_id"]]]]
        with self.fence:
            now = self.bundle
            if ([*now.generation], now.tensions.policy_version, self._endpoints(now.pin, custody["endpoint_shas"])) != (
                    custody["generation"], custody["policy_version"], custody["endpoint_shas"]):
                print("atlas: the index changed meanwhile; scores were discarded", file=sys.stderr)
                return
            if not spec == answer.get("model_spec") == self._nli_spec():
                print("atlas: the scores are not known to be of the model that is there; they were discarded", file=sys.stderr)
                return
            tensions = copy.deepcopy(now.tensions)
            report = tensions.merge_nli_results(rows, now.generation, _active(now.pin.source_obs), custody["policy_version"], spec)
            if report["merged"]:
                self._save_optional(tensions)
                self.bundle = now._replace(tensions=tensions)
            done = [pair for pair, _ in batch.values()]  # also those without comparable statements
            self.scored.update(done)
            self._end_turn(done)  # only here: a batch that failed or was rejected takes no turn from an older pair

    # --- images, sound, video and the pages of PDFs ---

    def _digested(self, sid: str) -> str:
        """The digest of a media file, read as a stream."""
        from .visual_open import stream_digest

        with self.media_file(sid) as (stream, size):
            if size > _most_bytes(sid):
                raise OSError("too large")
            return stream_digest(stream, size, self.root / sid)

    def _list_media(self, room: int = 0) -> None:
        """Digest the media files that are new or changed, those listed before first, then those to digest again, the longest
        waiting first, and publish the list if it differs. After a check of the folder up to `room` bytes, but at least one file, and
        no video that is larger than that; in quiet time all of them, a part at a time, and a change of the folder comes first."""
        quiet, more = not room, True
        while more:
            seen, spent, more, order = self.bundle, 0, False, {s: n for n, s in enumerate(self.media_seen)}
            same = lambda s: self.media_seen.get(s, (None,))[0] == self.stats[s]
            waiting = [s for s, st in self.stats.items() if media_obs.media_modality(s) not in (None, "pdf")
                       and st[1] <= _most_bytes(s) and (s in self.media_again or not same(s))]
            for sid in sorted(waiting, key=lambda s: (same(s), s not in seen.media_census.sources, order.get(s, 0), s)):
                if quiet:
                    self._give_way()
                if room and self.stats[sid][1] > room and media_obs.media_modality(sid) == "video":
                    continue  # it waits for quiet time, and what is smaller does not wait for it
                if spent and spent + self.stats[sid][1] > (room or QUIET_MEDIA_BYTES):
                    more = quiet
                    break
                spent, began = spent + self.stats[sid][1], time.monotonic()
                try:
                    sha = self._digested(sid)
                except (OSError, ValueError):
                    sha = ""
                if quiet and same(sid):  # a large collection is not read all the time
                    self.media_rest = max(self.media_rest, time.monotonic()) + REST * (time.monotonic() - began)
                if self._stat(sid) == self.stats[sid]:  # else the next check finds that it changed
                    before, self.media_seen[sid] = self.media_seen.pop(sid, None), (self.stats[sid], sha)
                    if self.media_seen[sid] != before:
                        self.media_due = True
                        self.media_waits = {s: wait for s, wait in self.media_waits.items() if s.source_id != sid}
                    self.media_again.discard(sid)
            if not self.media_due and all(s.modality == "pdf" or sid in self.stats and self.stats[sid][1] <= _most_bytes(sid)
                                          for sid, s in seen.media_census.sources.items()):
                return
            census, store = self._moved_media(seen.media_census, seen.media_obs, seen.generation, seen.pin.source_obs, self.stats,
                                               self.retry)
            if census.media_rev != seen.media_census.media_rev:
                self._cancel_media()
                if not self._publish_media(seen, census, store):
                    return  # it is still due
            self.media_due = False

    def _moved_media(self, census: MediaCensus, store: MediaObservationStore, generation: Generation, sources: Mapping[str, Any],
                     stats: Mapping[str, Any], pending: Iterable[str] = ()) -> tuple[MediaCensus, MediaObservationStore]:
        """Copies of both for `generation` and the files as they are now. What was read of a file goes with its bytes, and a
        transcript also with the model that made it. A secret found in a picture stays for as long as the very same bytes do, also
        when the index begins a new history, and
        while a file that is there is not listed yet: until it is digested, nobody knows that it is another one."""
        from .media_worker import stt_spec, video_stt_spec
        from .temporal import temporal_spec

        census, store = copy.copy(census), _own_copy(store)  # `update` replaces what it changes
        pending = frozenset(pending)  # present but not stat-able yet: an unbound secret must wait for its hash
        secrets = store._secret_verdicts()
        try:
            seen, unread = {}, []
            for sid, st in stats.items():
                if (kind := media_obs.media_modality(sid)) == "pdf":
                    entry = sources.get(sid, {})
                    if entry.get("kind") == "derived" and len(entry["content_sha256"]) == 64 and entry["byte_len"]:
                        seen[sid] = entry["content_sha256"], entry["byte_len"]
                elif kind and st[1] <= _most_bytes(sid):
                    then, sha = self.media_seen.get(sid, (None, ""))
                    if then == st and sha:
                        seen[sid] = sha, st[1]
                    else:
                        unread.append(sid)
            census.update(generation, seen, unread=unread)
            store.on_corpus_delta(generation, census, preserved=pending)
            store.retire_transcripts(stt_spec(), video_stt_spec)
            store.retire_video_temporal(temporal_spec())
        except Exception:  # noqa: BLE001 - the index is served without them
            traceback.print_exc()
            census, store = MediaCensus(generation), MediaObservationStore(generation)
        for sid, (_, sha, found) in secrets.items():
            if (now := census.sources.get(sid)) is None and (sid in stats or sid in pending):
                store.pixel_verdicts[sid] = [None, sha, found]  # of these bytes, in whatever life of the file
            elif now and now.raw_sha256 == sha and sid not in store.pixel_verdicts:
                store.pixel_verdicts[sid] = [now.occurrence_id, sha, found]
        return census, store

    def _publish_media(self, seen: Bundle, census: MediaCensus, store: MediaObservationStore) -> bool:
        """Serve `census` and `store`, both made from `seen`, once they are on disk, without the records and openings of media that
        they no longer vouch for. The generation stays what it is. Once media are saved they are served, even if the records cannot be
        saved yet: what is served overwrites the file later, and must not turn a secret found there into "clean" again."""
        def reconciled(traces: TraceStore) -> TraceStore:
            if not all(map(alive, traces.media_endpoints())):
                traces = copy.deepcopy(traces)
                traces.on_corpus_delta(now.generation, now.pin.source_obs, media_alive=alive)
            return traces

        with self.fence:
            now = self.bundle
            if (now.generation, now.media_census, now.media_obs) != (seen.generation, seen.media_census, seen.media_obs):
                return False
            alive = media_obs.media_alive(census, store)
            traces = reconciled(now.traces)
            try:
                if census is not seen.media_census:
                    census.save(self.index)
                store.save(self.index)
            except (OSError, ValueError):
                traceback.print_exc()
                return False
            traces = reconciled(traces)  # again: saving may have shed some of what was read
            # A session with nothing left is forgotten: else it would take the place of one in use.
            self.opens = {s: left for s, held in self.opens.items() if (left := {k: None for k in held if len(k) == 4 or alive(k)})}
            unread, name = self._unread_media(self.stats, store), "media_not_indexed"
            coverage = {k: v for k, v in now.coverage.items() if k != name} | ({name: unread} if unread else {})
            bundle = now._replace(traces=traces, media_census=census, media_obs=store, coverage=coverage)
            self._traces_dirty |= traces is not now.traces
            try:
                if self._traces_dirty:
                    traces.save(self.index)
                    self._traces_dirty = False
            except Exception:  # noqa: BLE001 - the media are saved: they are served before anything is said of the records
                self.bundle = bundle
                traceback.print_exc()
            self.bundle = bundle
            if store.video_temporal_progress != now.media_obs.video_temporal_progress:
                self._look_after_shards()
            return True

    @property
    def shard_folder(self) -> Path:
        from .temporal import FOLDER

        return self.index / FOLDER

    def _look_after_shards(self, *bad: str) -> None:
        """Have `_sweep_shards` look again, also at these videos, of which a file is not what it should be."""
        with self._shards_lock:
            self.shards_bad.update(bad)
            self.shards_due = True

    def _sweep_shards(self) -> None:
        """Delete the files of measurements that nothing published refers to, such as those of a video that was edited or of a job
        that was discarded, and measure a video again whose files are gone or were cut short. Only while no job may be writing
        one, and only in a folder that is really the one in the index. What fails, as for a file that somebody still reads, is
        still due."""
        if not self.shards_due or self.media_job is not None or self._bg_unreaped or self.read_only:
            return
        from .temporal import TEMPORAL_ROW_V1, delete_shards, shard_files, shard_path, temporal_spec

        with self._shards_lock:  # what is found from here on is for the next time
            bad, self.shards_bad, self.shards_due = self.shards_bad, set(), False
        folder, seen = self.shard_folder, self.bundle
        try:
            there = shard_files(folder)
        except (OSError, ValueError):
            self._look_after_shards(*bad)
            return
        used, broken = set(), {sid for sid in bad if sid in seen.media_obs.video_temporal_progress}
        for sid, identity, spec, shard in seen.media_obs.video_shards():
            name = shard_path(folder, identity, spec, shard["start_ms"], shard["end_ms"]).name
            used.add(name)
            if there.get(name, 0) <= shard["rows"] * TEMPORAL_ROW_V1.itemsize:
                broken.add(sid)
        try:
            if not delete_shards(folder, there.keys() - used):
                self._look_after_shards()
        except (OSError, ValueError):  # the folder was replaced meanwhile
            self._look_after_shards(*bad)
            return
        if broken:
            store = _own_copy(seen.media_obs)
            for sid in broken:
                store.restart_video_temporal(sid, temporal_spec())
            if not self._publish_media(seen, seen.media_census, store):
                self._look_after_shards(*broken)

    def _cancel_media(self) -> None:
        if self.media_job is not None:
            self._cancel_scoring()

    def _media_task(self, seen: Bundle) -> tuple[MediaSource, int | Speech | Slice | None] | None:
        """What to read next. Transcribing takes turns with everything else, for either can go on for hours."""
        speech, other = self._speech_task(seen), self._look_task(seen)
        return (other or speech) if self.spoke else (speech or other)

    def _postpone(self, source: MediaSource, reason: str) -> None:
        """Leave `source` for later: right away at first, then after ever longer waits, or once the file was written again."""
        times = self.media_waits.get(source, (0,))[0] + 1
        wait = 0.0 if times < MEDIA_TRIES else min(MAX_MEDIA_WAIT_S, MEDIA_WAIT_S * 2 ** min(times - MEDIA_TRIES, 10))
        self.media_waits[source] = times, time.monotonic() + wait, reason

    def _waits(self, source: MediaSource) -> bool:
        return source in self.media_waits and time.monotonic() < self.media_waits[source][1]

    def transcription_blocked(self, source: MediaSource, state: Mapping[str, Any] | None) -> str | None:
        """Why nothing is being done to transcribe a recording that got as far as `state`, None if it only has to wait its turn."""
        if self.read_only:
            return "read_only"
        times, _, reason = self.media_waits.get(source, (0, 0.0, ""))
        if times >= MEDIA_TRIES:
            return reason
        task = Speech(state["next_sample"], state["context_sample"]) if state else 0
        return "no_result" if self.media_tries[source, task] >= MEDIA_TRIES else (
            "excluded" if atlas.chunk.standalone_file_excluded(source.source_id) else None)

    def _speech_task(self, seen: Bundle) -> tuple[MediaSource, Speech] | None:
        """The next windows of a recording whose sound was located already, or of a video, if there is a model to transcribe them.
        Recordings and videos take turns."""
        from .media_worker import stt_spec, video_stt_spec

        census, store, spec = seen.media_census, seen.media_obs, stt_spec()

        def video_spec(source: MediaSource) -> str:
            entry = store.video_entry(source)
            return video_stt_spec(entry["audio_stream"], entry["origin_us"], spec)

        def first(followed: Iterable[str], state_of: Callable[[MediaSource], dict[str, Any] | None],
                  spec_of: Callable[[MediaSource], str]) -> tuple[MediaSource, Speech] | None:
            for sid in sorted(followed):
                source = census.sources.get(sid)
                if source is None or (state := state_of(source)) is None or state["stt_spec"] != spec_of(source):
                    continue
                task = source, Speech(state["next_sample"], state["context_sample"])
                if (state["next_sample"] < state["samples"] and self.media_tries[task] < MEDIA_TRIES and not self._waits(source)
                        and not atlas.chunk.standalone_file_excluded(sid)):
                    return task
            return None

        recording = first(store.transcript_progress, store.transcript_state, lambda source: spec)
        video = first(store.video_temporal_progress, store.video_stt_state, video_spec)
        task = (recording if self.spoke_video else video) if recording and video else recording or video
        return task if task and _moonshine.find_model()[0] == "ready" else None

    def _look_task(self, seen: Bundle) -> tuple[MediaSource, int | Slice | None] | None:
        """The next page or file to look at, or part of a video to measure. They take turns, for a long video has many parts."""
        page, part = self._page_task(seen), self._slice_task(seen)
        return (page if self.sliced else part) if page and part else page or part

    def _slice_task(self, seen: Bundle) -> tuple[MediaSource, Slice] | None:
        """The next seconds of a video that is not measured to its end, once its keyframes were read or cannot be. Where it goes on
        is in its own progress: that a file was looked at never means that all of it was."""
        from .temporal import temporal_spec

        census, store, spec = seen.media_census, seen.media_obs, temporal_spec()
        for source in sorted((s for s in census.sources.values() if s.modality == "video"), key=lambda s: s.source_id):
            state, looked = store.video_temporal_state(source, spec), store.page_progress.get(source.source_id)
            if (state and state["complete"] or self._waits(source) or atlas.chunk.standalone_file_excluded(source.source_id)
                    or not (looked and tuple(looked[:2]) == source[1:3]) and self.media_tries[source, 0] < MEDIA_TRIES):
                continue
            task = source, Slice(state["complete_until_ms"] if state else 0)
            if self.media_tries[task] < MEDIA_TRIES and not store.video_overflow(source):
                return task
        return None

    def _page_task(self, seen: Bundle) -> tuple[MediaSource, int | None] | None:
        """The next file, or page of a PDF, where None asks for the signatures of all its pages. Files before
        PDFs, and PDFs with pages that hold hardly any text before the others."""
        census, store, listed = seen.media_census, seen.media_obs, seen.pin.source_obs

        def rank(source: MediaSource) -> tuple:
            pdf = source.modality == "pdf"
            return pdf, pdf and not listed.get(source.source_id, {}).get("ocr_candidates"), source.modality == "video", source.source_id

        capped = store.stt_progress_capped
        for source in sorted(census.sources.values(), key=rank):
            sid, progress = source.source_id, store.page_progress.get(source.source_id)
            done = progress[2] if progress and tuple(progress[:2]) == source[1:3] else ()
            if self._waits(source):
                continue
            if source.modality == "audio":  # looked at once it is followed, or once it cannot be for want of room
                pages = [] if store.transcript_state(source) or store.stt_overflow(source) or done and capped else [0]
            elif source.modality != "pdf":
                pages = [] if done else [0]
            elif (sigs := self.page_sigs.get(source)) is None:  # not asked for since this process began
                pages = [] if done and len(done) >= self._page_count(seen.pin, sid) else [None]
            else:
                pages = [] if len(done) >= len(sigs) else store.pages_to_extract(census, source, sigs)
            for page in pages:
                if self.media_tries[source, page] < MEDIA_TRIES and not atlas.chunk.standalone_file_excluded(sid):
                    return source, page
        return None

    @staticmethod
    def _page_count(pin: Any, sid: str) -> int:
        """How many pages an indexed PDF has: those with a passage in the index, and those that were found to have no text."""
        shown = {pin.pointers[int(u)].locator for u in pin._generation.source_to_units.get(sid, ())}
        return len(shown) + (pin.source_obs[sid].get("uncovered_pages") or 0)

    def _start_media(self) -> bool | None:
        """Hand one file, one page or one part of a recording or a video to the process that reads media, without waiting for it. Only one, so that even a slow
        computer finishes it in time. False if there is none or it could not be started, None if it was turned away."""
        from .media_worker import extractor_spec, stt_spec
        from .temporal import own_folder, temporal_spec

        seen = self.bundle
        if self.media_job or self.read_only or (task := self._media_task(seen)) is None:
            return False
        source, page = task
        if isinstance(page, Slice):
            try:
                own_folder(self.shard_folder)
            except FileNotFoundError:
                pass  # it is made when the first file is written
            except (OSError, ValueError) as exc:
                self._postpone(source, getattr(exc, "reason", "unreadable"))
                return False
        custody = {"generation": list(seen.generation), "media_rev": seen.media_census.media_rev,
                   "policy_digest": seen.media_obs.policy_digest, "extractor_spec": extractor_spec(), "stt_spec": stt_spec()}
        about = {**dict(zip(("source_id", "occurrence_id", "raw_sha256"), source)), "path": str(self.root / source.source_id)}
        if source.modality == "pdf":
            about |= {"pages": [], "signatures": True} if page is None else {"pages": [page]}
        elif isinstance(page, Speech):
            # After a failure only the next window, so that one that ends the process does not cost those before it.
            about |= {**page._asdict(), **({"windows": 1} if self.media_tries[task] else {})}
            if source.modality == "video":
                about["samples"] = seen.media_obs.video_stt_state(source)["samples"]
        elif isinstance(page, Slice):
            custody |= {"temporal_spec": temporal_spec(), "task_start_ms": page.task_start_ms}
            about |= self._slice_request(source, seen.media_obs.video_temporal_state(source, custody["temporal_spec"]), page)
        if source.modality == "video":
            about |= {"corpus_root": str(self.root), "index_dir": str(self.index)}
        kind = {"pdf": "pdf_pages", "image": "images", "audio": "audio_wavs", "video": "videos"}[source.modality]
        try:
            room = VIDEO_ROOM if source.modality == "video" else MEDIA_ROOM
            atlas.ram_guard.admit_process_tree_rss(room, "media worker", extra_pids=self._worker_pids())
        except RuntimeError as exc:
            print(f"atlas: reading media waits for memory: {exc}", file=sys.stderr)
            return False
        future = self._worker_sup.try_start(MEDIA_MODULE, {"custody": custody, kind: [about]})
        if self._refused(future):
            return None
        if future.done() and (result := future.result()).status == "start_failed":  # still due; meanwhile scoring may have the slot
            print(f"atlas: reading media could not be started: {result.error}", file=sys.stderr)
            return False
        self.media_job, self.spoke = (future, custody, source, page), isinstance(page, Speech)
        if self.spoke:
            self.spoke_video = source.modality == "video"
        else:
            self.sliced = isinstance(page, Slice)
        if isinstance(page, Slice):  # it leaves a file, whether or not its answer is of use
            self._look_after_shards()
        future.add_done_callback(self._wake_when_done)
        return True

    def _slice_request(self, source: MediaSource, state: Mapping[str, Any] | None, task: Slice) -> dict[str, Any]:
        """What the process that reads media needs to measure the next part of a video: also the rows before it, to compare with."""
        from . import media_worker, temporal

        context: list[dict[str, Any]] = []
        for shard in reversed(state["shards"] if state else ()):
            if shard["end_ms"] <= task.task_start_ms - temporal.BASE_MAX * 1000:
                break
            context.insert(0, shard)
        return {**task._asdict(), "slice_ms": media_worker.VIDEO_SLICE_MS, "shard_dir": str(self.shard_folder), "context": context}

    def _merge_media(self) -> None:
        """Keep what the finished job read, if everything it was given is still what is being served."""
        from .media_worker import extractor_spec, stt_spec
        from .temporal import temporal_spec

        if self.media_job is None or not self.media_job[0].done():
            return
        (future, custody, source, page), self.media_job = self.media_job, None
        result = future.result()
        released = self._release_worker(result)
        if not released or result.status == "unreaped":
            return
        answer = result.payload or {}
        if result.status in ("cancelled", "busy", "start_failed", "containment_error"):
            return  # it never ran to its end, which says nothing about the file: it is still due
        seen = self.bundle
        census, store = seen.media_census, seen.media_obs
        if (custody["generation"], custody["media_rev"], custody["policy_digest"], custody["extractor_spec"], custody["stt_spec"]) != (
                [*seen.generation], census.media_rev, store.policy_digest, extractor_spec(), stt_spec()) or (
                custody.get("temporal_spec", temporal_spec()) != temporal_spec()) or (
                not census.is_active(*source[:3])):
            print("atlas: the files changed meanwhile; what was read of one was discarded", file=sys.stderr)
            return
        [found] = answer.get("results") or [{}]
        answered = result.ok and (answer.get("custody"), answer.get("extractor_spec")) == (custody, custody["extractor_spec"]) and tuple(
            found.get(k) for k in ("source_id", "occurrence_id", "raw_sha256")) == source[:3]
        if answered:
            if found["status"] == "stale_source":
                self.suspect(source.source_id)
            model = found.get("stt_status", "ready")
            if (why := found["status"] if found["status"] in ("stale_source", "unreadable", "deferred") else model) != "ready":
                self._postpone(source, why)  # the file or the model cannot be read now, or there was no time: no fault of what is in it
                return
            self.media_waits.pop(source, None)
        elif result.ok:  # it came, but is not about what was asked: nothing follows from it, but to ask again later
            print("atlas: an answer about media was not to what was asked; it was discarded", file=sys.stderr)
            self._postpone(source, "no_result")
            return
        self.media_tries[source, page] += 1  # until it turns out to be done
        if isinstance(page, Speech):
            self._merge_speech(seen, result, custody, source, page, found if answered else {})
            return
        if isinstance(page, Slice):
            self._merge_slice(seen, result, custody, source, page, found if answered else {})
            return
        if not answered:
            print(f"atlas: reading media gave no result: {result.status} {result.error}", file=sys.stderr)
            return
        if found["status"] != "ok":
            return
        if source.modality == "pdf" and page is None:
            self.page_sigs[source] = found["page_sigs"]
            return
        if source.modality == "video":  # known from now on, whether or not it can be written down
            self.remember_secrets(source, [ms for o in found["observations"] if o["metadata"].get("secret_hits")
                                           and (ms := video_moment(o["locator"])) is not None])
        store = _own_copy(store)
        for observation in found["observations"]:
            try:
                store.add(census, source, **observation)
            except ValueError:  # too large to keep
                traceback.print_exc()
        pages = found.get("pages", [{"page": 0, "status": "ok"}])
        late = any(o["metadata"].get("ocr_status") == "deferred" for o in found["observations"])
        if source.modality == "audio":
            store.begin_transcript(census, source, stt_spec(), rate=found["sample_rate"], samples=found["samples"])
        if not late and all(entry["status"] == "ok" for entry in pages):
            store.mark_page_extracted(census, source, page or 0, pages[0].get("v2_page_dep_sig", "unknown"))
        if self._publish_media(seen, census, store) and store.page_progress.get(source.source_id, [0, 0, ()])[2].count(page or 0):
            del self.media_tries[source, page]

    def _merge_speech(self, seen: Bundle, result: WorkerResult, custody: Mapping[str, Any], source: MediaSource, task: Speech,
                      found: Mapping[str, Any]) -> None:
        """Keep the windows that were transcribed, and go on after them next time. One that `MEDIA_TRIES` jobs could not read
        is left out and noted as a gap. `found` is empty if there was no valid answer."""
        census, store = seen.media_census, _own_copy(seen.media_obs)
        state = (store.video_stt_state if source.modality == "video" else store.transcript_state)(source)
        spec = state["stt_spec"] if state else ""
        if state is None or (state["next_sample"], state["context_sample"]) != task:
            return
        if found.get("status") == "ok" and found["stt_spec"] == spec and found["next_sample"] > task.start_sample:
            for observation in found["observations"]:
                store.add(census, source, **observation)
            onward = {k: found[k] for k in ("next_sample", "context_sample", "gaps")}
        elif self.media_tries[source, task] < MEDIA_TRIES:
            print(f"atlas: transcribing gave no result: {result.status} {result.error or found.get('status')}", file=sys.stderr)
            return
        else:
            from .media_worker import STT_WINDOW_S
            end = min(state["samples"], task.start_sample + int(STT_WINDOW_S * state["rate"]))
            onward = {"next_sample": end, "context_sample": None,
                      "gaps": [[at * 1000 // state["rate"] for at in (task.start_sample, end)] + ["failed"]]}
        (store.advance_video_stt if source.modality == "video" else store.advance_transcript)(census, source, spec, **onward)
        if self._publish_media(seen, census, store):
            del self.media_tries[source, task]

    def _merge_slice(self, seen: Bundle, result: WorkerResult, custody: Mapping[str, Any], source: MediaSource, task: Slice,
                     found: Mapping[str, Any]) -> None:
        """Keep the seconds of a video that were measured, once their file was checked, and go on after them next time. Those of
        which `MEDIA_TRIES` jobs said that they are `UNMEASURABLE` are left out and noted as a gap, if it is known that there are any.
        `found` is empty if there was no valid answer, and then nothing moves on."""
        from . import media_worker, temporal

        census, store, spec, folder = seen.media_census, _own_copy(seen.media_obs), custody["temporal_spec"], self.shard_folder
        state = store.video_temporal_state(source, spec)
        if (state["complete_until_ms"] if state else 0) != task.task_start_ms or state and state["complete"]:
            return

        def restart() -> None:
            """What was measured before cannot be read any more: begin again, but not for ever."""
            self.media_tries[source, "restart"] += 1
            if self.media_tries[source, "restart"] <= MEDIA_TRIES:
                store.restart_video_temporal(source.source_id, spec)
                self._publish_media(seen, census, store)

        status = found.get("status")
        if status == "shard_invalid":
            restart()
            return
        try:
            if status == "ok" and (found["temporal_spec"], found["task_start_ms"]) == (spec, task.task_start_ms):
                if found["shard"]:
                    temporal.load_reference(folder, source[:3], spec, found["shard"])
                onward = {k: found[k] for k in ("complete_until_ms", "complete", "duration_ms", "origin_us", "video_stream", "audio_stream",
                                                "shard", "gaps", "stt_rate", "stt_samples")}
            elif (("visual_input_too_large" if status == "decoder_memory_limit" else status) not in UNMEASURABLE  # its pictures are too large
                    or self.media_tries[source, task] < MEDIA_TRIES or state is None or state["origin_us"] is None
                    or state["duration_ms"] <= task.task_start_ms):
                print(f"atlas: measuring a video gave no result: {result.status} {result.error or status}", file=sys.stderr)
                return
            else:
                end = min(state["duration_ms"], task.task_start_ms + media_worker.VIDEO_SLICE_MS)
                onward = {**{k: state[k] for k in ("duration_ms", "origin_us", "video_stream", "audio_stream", "stt_rate", "stt_samples")},
                          "complete_until_ms": end, "complete": end >= state["duration_ms"], "shard": None,
                          "gaps": [[task.task_start_ms, end, "failed"]]}
            store.advance_video_temporal(census, source, temporal_spec=spec, task_start_ms=task.task_start_ms, stt_spec=media_worker.video_stt_spec(
                onward["audio_stream"], onward["origin_us"], custody["stt_spec"]), **onward)
            state = store.video_temporal_state(source, spec)
            try:
                joined = temporal.join_shards(folder, source[:3], spec, state["shards"], finished=state["complete"])
            except temporal.TemporalError as exc:
                if exc.reason != "shard_redirected":  # else what was measured may still be there
                    restart()
                return
            store.replace_video_shards(census, source, spec, joined)
        except (ValueError, LookupError, TypeError, OSError) as exc:  # nothing of it is published; its file is swept
            print(f"atlas: the measurements of a video were discarded: {getattr(exc, 'reason', type(exc).__name__)}", file=sys.stderr)
            return
        if self._publish_media(seen, census, store):
            del self.media_tries[source, task]

    # --- replacing the index that was built to answer sooner ---

    def _cancel_encoding(self) -> None:
        if (job := self.encoding) is not None:
            job.cancelled.set()
        with self._scheduler:
            self._scheduler.notify_all()

    def _go_on(self, job: _Encoding) -> None:
        """Raise if `job` should end: before every file it reads, before every run of the model and before it is saved. The
        writer looks at the folder all the while and cancels it for an edit, a deletion or a file to read again."""
        def changed() -> bool:
            now = self.bundle
            return (self.stopping.is_set() or job.cancelled.is_set() or now is None or now.generation != job.generation
                    or self.policy != job.policy or self._stat(self.index / "manifest.json") != job.manifest_stat)

        cooperative = job.thread is not None and threading.get_ident() == job.thread.ident
        with self._scheduler:
            while True:
                if changed():
                    self._scheduler.notify_all()
                    raise InterruptedError("what it was made from has changed")
                foreground = self._foreground_busy()
                occupied = (self._bg_worker_reserved or self._bg_unreaped or self.job is not None or self.media_job is not None
                            or self._showing())
                worker_turn = self._bg_worker_wanted and self._encode_turn_seq > self._last_worker_encode_seq
                if not cooperative or not foreground and not occupied and not worker_turn:
                    if cooperative:
                        self._encode_paused = False
                        self._encode_turn_seq += 1
                        self._scheduler.notify_all()
                    break
                self._encode_paused = True
                self._scheduler.notify_all()
                if self._bg_worker_wanted and not self._bg_worker_woke:
                    self._bg_worker_woke = True
                    self.wake.set()
                grace = self._last_fg_done + self.FG_GRACE_S - time.monotonic()
                only_grace = foreground and self._fg_active == 0 and not occupied and not worker_turn
                self._scheduler.wait(max(0.0, grace) if only_grace else None)
            atlas.ram_guard.admit_host_ram_allocation(ENCODE_ROOM, "encoding passages")
            atlas.ram_guard.admit_process_tree_rss(ENCODE_ROOM, "encoding passages", extra_pids=self._worker_pids())

    def _encode(self, job: _Encoding) -> None:
        """The thread of `job`: build the index from the files of its generation, and nothing else. It publishes nothing."""
        def files() -> Iterator[tuple[str, bytes]]:
            for sid, entry in sorted(job.census.items()):
                if entry["byte_len"] == 0:
                    continue
                self._go_on(job)
                raw = atlas.chunk._read_scanned_file(self.root / sid, self.root, (self.index,), MAX_TEXT_BYTES,
                                                     container=job.policy and atlas.chunk.container_kind(sid) is not None)
                if not isinstance(raw, bytes) or hashlib.sha256(raw).hexdigest() != entry["content_sha256"]:
                    self.suspect(sid)
                    raise InterruptedError("a file changed")
                yield sid, raw

        def encoded(n: int) -> None:
            job.done += n

        try:
            self._go_on(job)
            # The one that is to serve: only vectors made as an edit will make them, one text at a time, can be reused then.
            encoder = atlas.embed.make_living_onnx_encoder(job.target, on_batch=lambda _done, _total: self._go_on(job))
            job.encoder_id = encoder.model_id
            snap = atlas.AtlasSnapshot.build_from_sources(
                files(), _Interruptible(encoder, lambda: self._go_on(job), encoded), include_containers=job.policy, max_degree=0,
                empty_sources=[s for s, e in job.census.items() if e["byte_len"] == 0], max_subspans=1)
            self._go_on(job)
            if _identities(snap.source_census) != _identities(job.census):
                raise InterruptedError("a file changed")
            self._go_on(job)
            encoder.encode_queries(["ready"])  # loaded here, so that the first question need not wait for it
            encoder._on_batch = None  # the promoted encoder outlives this build job
            job.result = atlas.Atlas(snap, encoder), encoder
        except InterruptedError:
            pass
        except Exception as exc:  # noqa: BLE001 - the index being served is not affected
            job.error = exc
        finally:
            with self._scheduler:
                if self.encoding is job:
                    self._encode_paused = False
                self._scheduler.notify_all()
            job.over.set()
            self.wake.set()

    def _differing(self, census: Mapping[str, Any]) -> set[str]:
        """Compare the whole folder with `census` by reading every file: what was added, removed or changed, whatever its size
        and time say, and every file or folder that cannot be read, of which nothing is assumed. Nobody is served meanwhile,
        since what was recorded now would be lost with the index that is being replaced."""
        c, (stats, failed) = atlas.chunk, self._look()
        differing = {*failed, *(census.keys() - stats.keys())}
        for sid in stats.keys() - differing:
            if self.stopping.is_set():
                raise InterruptedError("stopping")
            entry, container = census.get(sid), c.container_kind(sid) is not None
            if container and not self.policy:  # switched off: never read
                same = entry is None
            else:
                try:
                    found = c._read_scanned_file(self.root / sid, self.root, (self.index,), MAX_TEXT_BYTES,
                                                 entry["content_sha256"] if entry else "0" * 64, container=container)
                except OSError:
                    found, same = None, False
                else:  # a file that is not indexed must be one that never is: not text, or too large
                    same = found is c._UNCHANGED or (entry is None if not isinstance(found, bytes) else
                                                     entry is not None and not found and entry["byte_len"] == 0)
            if not same:
                differing.add(sid)
        after, failed = self._look()  # nor has anything come or gone while the others were read
        return differing | set(failed) | {s for s in stats.keys() | after.keys() if stats.get(s) != after.get(s)}

    def _no_memory(self, rest: _MemoryRest, phase: str, exc: MemoryError) -> None:
        """Let that work rest, before anything that needs memory, and note why beside the index. The note is kept after a
        recovery; whatever of it cannot be had is null, and a note that cannot be written changes nothing. Never raises."""
        rest.failed()
        with contextlib.suppress(Exception):
            measured: dict[str, int | None] = {}
            for name, measure in (("rss_bytes", _own_rss), ("available_physical_bytes", lambda: atlas.ram_guard._host_ram_bytes()[1])):
                measured[name] = None
                with contextlib.suppress(Exception):
                    measured[name] = measure()
            tree = None
            with contextlib.suppress(Exception):
                tree = self._tree_rss()
            for name in ("tree_rss_bytes", "children_rss_bytes", "process_count"):
                measured[name] = tree.get(name) if tree else None
            _write_private(self.index / DIAG_FILE, {
                "schema": "atlas.daemon_diag.v1", "utc": time.strftime(UTC, time.gmtime()), "phase": phase,
                "exception": type(exc).__name__[:200], "message": _memory_message(exc), **measured})

    def _advance_encoding(self) -> None:
        """After a check of the folder: publish the index that is ready, begin one, or end one whose files are no longer right."""
        if (job := self.encoding) is not None:
            if self.bundle.generation != job.generation or self.retry:  # or a file or folder cannot be read now
                self._cancel_encoding()
            if not job.over.is_set():
                return
            job.thread.join()
            try:
                if job.error is not None:
                    raise job.error
                if job.result is None:
                    raise InterruptedError("cancelled")
                self._commit_encoding(job)
                self.encoding_memory.succeeded()
                return
            except InterruptedError:  # begun again after the next check that finds nothing new
                self.encode_after, self.encode_note = time.monotonic() + self.poll_s, "ready (lexical); the ONNX index is begun again"
            except Exception as exc:  # noqa: BLE001 - search by words goes on; it is tried again, ever more rarely
                if isinstance(exc, MemoryError):
                    self._no_memory(self.encoding_memory, "encoding", exc)
                    self.encode_after = self.encoding_memory.until
                else:
                    self.encode_after, self.encode_wait = time.monotonic() + self.encode_wait, min(2 * self.encode_wait, RETRY_ENCODING_S[1])
                _print_failure(exc)
                self.encode_note = f"ready (lexical); the ONNX index has to wait: {_told(exc)}"[:200]
                if self.encoder is None:  # it failed after the swap: open what was saved at once
                    self.wake.set()
            finally:
                job.result, self.encoding = None, None
                with self._scheduler:
                    self._encode_paused = False
                    self._scheduler.notify_all()
        if self.target is None or time.monotonic() < self.encode_after:
            return
        with self._scheduler:
            if (self._holds_back() or self._bg_unreaped or self._bg_worker_reserved or self._showing()
                    or self._worker_sup.is_slot_occupied() or self._worker_sup.active_worker_pid() is not None):
                return
        snap, promise = self.atlas.snapshot, self.chosen.get("provisional_onnx_target", {})
        if promise.get("lineage_id") != snap.lineage_id:  # another program put an index of its own here: it stays as it is
            self._nothing_to_replace("recorded in the index")
            return
        if self.retry:  # it could not be published: nobody knows what those files say
            self.encode_note = "ready (lexical); the ONNX index has to wait for files that cannot be read now"
            return
        job = None
        try:
            job = _Encoding(self.bundle, dict(snap.source_census), self.policy, self.target, self.manifest_stat)
            job.thread = threading.Thread(target=self._encode, args=(job,), name="atlas-encode", daemon=True)
            self.encoding = job
            job.thread.start()
            atlas.ram_guard.timing_event("background_encoding_start", units=job.total)
        except (RuntimeError, MemoryError) as exc:  # no thread is available, or no memory for one: nothing is left to wait for
            self.encoding = None
            with self._scheduler:
                self._scheduler.notify_all()
            if job is not None:
                job.cancelled.set()  # should it have begun after all, it ends by itself and publishes nothing
            if isinstance(exc, MemoryError):
                self._no_memory(self.encoding_memory, "encoding", exc)
                self.encode_after = self.encoding_memory.until
                self.encode_note = f"ready (lexical); the ONNX index has to wait: {_told(exc)}"[:200]
            else:
                self.encode_after = time.monotonic() + self.encode_wait

    def _nothing_to_replace(self, reason: str) -> None:
        """There is nothing left to replace."""
        self.target, self.encoder_reason, self.encode_note = None, reason, ""
        self.chosen.pop("provisional_onnx_target", None)
        self._save_chosen()

    def _commit_encoding(self, job: _Encoding) -> None:
        """Save the index `job` built in place of the one it was made from, and serve it from its files like any other commit.
        It has a history of its own: pointers and cursors of the old one are refused, its traces end, and if anything changed
        before, its journal says that this is not known."""
        (built, encoder), job.result = job.result, None
        encoded_with = {built.snapshot.encoder_id, encoder.model_id}

        def recheck(_token: str) -> None:
            """The last thing before the manifest is replaced, under its lock."""
            if differing := self._differing(job.census):
                self.retry |= differing  # read again now, also what looks the same by its size and time
                self.wake.set()
                raise InterruptedError("the folder is not what was encoded")
            now = atlas.embed.make_living_onnx_encoder(job.target)  # by the bytes of the model that are there
            if self.target != job.target or encoded_with | {now.model_id} != {job.encoder_id}:
                raise InterruptedError("the model is not the one that encoded")
            self._go_on(job)

        self._go_on(job)
        self._cancel_scoring()
        old, saved = self.bundle, False
        try:
            built.save(self.index, expected_manifest_token=job.token, before_replace=recheck, lexical_cache=False)
            saved = True
        except atlas.snapshot.SnapshotConflict as exc:  # another process has saved: the next check looks at what is there
            self.manifest_stat = None
            raise InterruptedError("the index was replaced") from exc
        finally:
            if not saved and self._stat(self.index / "manifest.json") != job.manifest_stat:
                self.atlas = self.encoder = self.manifest_stat = None  # whatever is there now is opened afresh
        self.atlas, self.encoder = built, encoder
        del built
        self.encoder_mode = "onnx"
        self._nothing_to_replace(job.target.reason)
        if lost := len(old.traces.agent_notes) + len(old.traces.conflict_trails):
            self.notices = [f"{lost} notes and conflicts recorded before the ONNX index was ready were cleared with the old index."]
        units = old.pin._generation.source_to_units  # the previews are of the same passages, which `_table` checks
        self.fresh = {**{s: (e[0], e[3], list(zip((d.decode() for d in old.pin.p_sha[units[s]].tolist()), e[4])), e[6], e[7])
                         for s, e in self.table.sources.items()}, **self.fresh}
        self._committed()
        self.replacement = self.steps[-1].generation
        if not self._reopen():
            self.ready.clear()
            self.manifest_stat = None
            self.wake.set()
            return
        with atlas.ram_guard.timing_stage("publication"):
            self._publish(self.stats)

    def _end_encoding(self) -> None:
        """Before the last things are saved: the threads are gone, and so is what they made."""
        if self.search is not None:
            self.search[0].shutdown()
        while self._is_warming():  # loading a model cannot be interrupted
            self._serve(0.05)
        if (job := self.encoding) is not None:
            self._cancel_encoding()
            while not job.over.is_set():
                self._serve(0.05)
            job.thread.join()
            job.result, self.encoding = None, None
            with self._scheduler:
                self._encode_paused = False
                self._scheduler.notify_all()

    def _fade(self) -> None:
        """Old signals fade, negligible ones go, memory is returned. The stores' caps keep it fast."""
        self.last_quiet = time.monotonic()
        with self.fence:
            traces = copy.deepcopy(self.bundle.traces)
            traces.flush_coaccess(self.bundle.generation, self.bundle.pin.source_obs)
            traces.advance(1)
            for table in (traces.units, traces.coaccess_edges, traces.churn):
                for key in [k for k in table if max(traces._now(table, k)) < MIN_SIGNAL]:
                    del table[key]
            traces._drop_unreferenced()
            traces.save(self.index)
            self.bundle = self.bundle._replace(traces=traces)
        gc.collect()

    def _work(self) -> None:
        """The writer thread, from its first check of the folder to the last thing that is saved."""
        ticks, deferred, wait = 0, 0, 0.0
        self.writer, self.accepting = threading.get_ident(), True
        while not self.stopping.is_set():
            changed, due_full = False, ticks % self.reconcile_every == 0
            with self.refreshing:  # whoever asks from here on needs the check after this one
                self.captured, self.pending = self.pending, []
            # Reading every file is put off while somebody waits, but not for good: then they may be told `timeout`.
            full = due_full and not (self.captured and ticks and deferred < MAX_DEFERRED)
            deferred = deferred + 1 if due_full and not full else 0
            try:
                changed = self._tick(full=full)
                self._settle("not_published" if not self.ready.is_set() else "read_only" if self.read_only else
                             "incomplete_scan" if self.retry else "")
                if self.bundle is not None and self.encoder is not None:
                    self._advance_encoding()
                if not changed and self.bundle is not None:
                    self._quiet()
                self.writer_memory.succeeded()
            except (Exception, SystemExit) as exc:  # keep serving the last good generation and try again
                self.state, self.manifest_stat = "failed" if self.bundle is None else "blocked", None
                self.detail = _told(exc)
                if self.bundle is not None:
                    self.ready.set()
                try:
                    _print_failure(exc)
                    self._settle("maintenance_failed")
                except MemoryError:  # who waits is told `timeout`
                    pass
                if isinstance(exc, MemoryError):
                    self._no_memory(self.writer_memory, "writer", exc)
            ticks, self.last_tick = ticks + (full or not due_full), time.monotonic()
            wait = self.poll_s if changed or self.encoding or not wait else min(2 * wait, 12 * self.poll_s)  # 5 s -> 10 -> 20 -> 40 -> 60
            now, rest, later = time.monotonic(), self.writer_memory.until, self.encoding_memory.until
            due = rest if rest > now else min(now + wait, later) if later > now else now + wait
            while not self.stopping.is_set() and (left := rest - time.monotonic()) > 0:
                self._serve(left)  # nothing but the end of the daemon shortens a rest for want of memory
            while not self.wake.is_set() and (left := due - time.monotonic()) > 0:
                self._serve(left)
            self.wake.clear()
            self._serve_all()
        self._settle("stopping")
        self._end_encoding()
        while self.accepting or not self.requests.empty():  # requests under way are answered until `run` has seen the last
            self._serve(1.0)
        try:
            self._keep_coaccess()
        except Exception as exc:  # noqa: BLE001 - the main thread turns this into a failed exit
            self.final_flush_error = f"{type(exc).__name__}: {exc}"[:2000]
            self.state, self.detail = "blocked", f"final trace flush failed: {self.final_flush_error}"[:200]
            print(f"atlas: {self.detail}", file=sys.stderr)
        finally:
            self.final_flush_done = True

    def _hang_up(self) -> None:
        for conn in list(self.clients):
            with contextlib.suppress(OSError):
                conn.shutdown(socket.SHUT_RDWR)

    def run(self) -> int:
        self.index.mkdir(parents=True, exist_ok=True)
        tlock, tlock_held = atlas.snapshot._process_daemon_lock(self.index), False
        lock, server, threads = os.open(self.index / "daemon.lock", os.O_RDWR | os.O_CREAT, 0o600), None, []
        try:
            if not atlas.snapshot._try_os_lock(lock):
                print(f"atlas: another process already serves {self.root}", file=sys.stderr)
                return LOCK_HELD_EXIT
            if not tlock.acquire(blocking=False):
                atlas.snapshot._os_unlock(lock)
                print(f"atlas: another process already serves {self.root}", file=sys.stderr)
                return LOCK_HELD_EXIT
            tlock_held = True
            self.pdf = atlas.extract.pdf_worker = atlas.extract.PdfWorker()
            self.pdf.run = self._extract_once(self.pdf.run)
            server = LoopbackServer(0, _Handler)
            server.owner = self
        finally:
            if server is None:  # nothing was started that could still need the lock
                if self.pdf is not None:
                    self.pdf.close()
                    atlas.extract.pdf_worker = None
                os.close(lock)
                if tlock_held:
                    tlock.release()
        try:
            _write_private(self.index / "daemon.json", {
                "schema": "atlas.daemon.v1", "host": "127.0.0.1", "port": server.server_address[1],
                "instance_id": self.instance_id, "bearer_token": self.token, "corpus_root": str(self.root),
                "index_dir": str(self.index), "pid": os.getpid(), "started_utc": time.strftime(UTC, time.gmtime())})
            for target, args in ((self._work, ()), (server.serve_forever, (0.1,))):
                threads.append(threading.Thread(target=target, args=args, daemon=True))
                threads[-1].start()
            with contextlib.suppress(KeyboardInterrupt):
                while not self.stopping.wait(1.0):  # short waits keep Ctrl+C working on Windows
                    pass
        finally:
            try:
                # In this order. If a step raises, the lock stays held until the process ends, and its threads with it.
                self.stop()
                self.gate.close()  # no new request
                for supervisor in (self._show_sup, self._worker_sup):
                    while not supervisor.cancel_and_reap(close=True):  # its process is gone before the lock is
                        pass
                if len(threads) == 2 and threads[1].ident is not None:
                    server.shutdown()  # no new connection
                while not self.gate.drained(DRAIN_S):  # every request under way is answered
                    self._hang_up()  # its client may have stopped reading
                with self.desk:
                    self.accepting = False
                self.wake.set()
                for thread in threads:
                    if thread.ident is not None:
                        thread.join()  # the writer has finished or given up its commit, and saved what was still buffered
            finally:
                try:
                    self.pdf.close()
                    self.extracts.clear()  # nothing can add to it any more
                    atlas.extract.pdf_worker = None
                    self._hang_up()
                    server.server_close()
                    if (read_descriptor(self.index) or {}).get("instance_id") == self.instance_id:
                        atlas.snapshot._replace_with_retry(self.index / "daemon.json", old := self.index / "daemon.json.old")
                        old.unlink()  # renamed first: Windows cannot delete a file while a client has it open
                finally:
                    os.close(lock)  # deleting the file would let two daemons lock different files
                    tlock.release()
        return int(not self.final_flush_done or bool(self.final_flush_error))


def cmd_daemon(argv: list[str]) -> int:
    place, args = parse_place("daemon", argv, options=True)
    os.environ.update({"CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES", "-1"), **absolute_model_paths()})
    return Daemon(place, vars(args)).run()


def _show(place: Place, status: Mapping[str, Any]) -> int:
    watch, gaps, files = status["watch_state"], status.get("coverage_gaps", {}), status.get("files", 0)
    print(f"{place.root}: {watch['state']} ({files} files, process {status['pid']}) {watch.get('detail', '')}")
    if (encoder := status.get("encoder", {})).get("mode"):
        print(f"  encoder: {encoder['mode']} ({encoder['reason']})")
    print(*(f"  {k.replace('_', ' ')}: {v}\n" for k, v in gaps.items() if v and k != "notices"),
          *(f"  {line}\n" for line in gaps.get("notices", ())), sep="", end="")
    return int(watch["state"] == "failed")


def cmd_start(argv: list[str]) -> int:
    place, args = parse_place("start", argv, options=True)
    require_model("start", args)
    options = daemon_options(args)
    if connect_daemon(place, "status"):
        print("Already running. To change its options, run `atlas stop` first.")
    try:
        return _show(place, ensure_daemon(place, "status", options)[1]["status"])
    except OSError as exc:
        print(f"atlas start: {exc}", file=sys.stderr)
        return 1


def cmd_status(argv: list[str]) -> int:
    place, _ = parse_place("status", argv)
    if link := connect_daemon(place, "status"):
        return _show(place, link[1]["status"])
    print(f"{place.root}: not running. `atlas start` starts it.")
    return 1


def _stop_if(place: Place, expected: int) -> tuple[Any, str]:
    """Ask the daemon to stop if it is process `expected` and still the instance described now: (its connection, why not)."""
    doc = read_descriptor(place.index) or {}
    if type(pid := doc.get("pid")) is not int:
        return None, f"not stopped: no background process is on record here, so none is known to be process {expected}."
    if pid != expected:
        return None, f"not stopped: the background process on record is {pid}, not {expected}."
    link = connect_daemon(place, "stop_if", doc, expected_pid=expected, expected_instance_id=doc.get("instance_id"))
    if link is None:
        return None, f"process {expected} did not confirm that it is stopping. `atlas status` shows whether one still runs."
    if (answer := link[1].get("stop_if")) == "accepted":
        return link, ""
    return None, (f"not stopped: the background process is not the expected process {expected}." if answer == "refused" else
                  "not stopped: the background process is of an older version, which cannot check --expected-pid.")


def cmd_stop(argv: list[str]) -> int:
    place, args = parse_place("stop", argv)
    if args.expected_pid is not None:
        link, why = _stop_if(place, args.expected_pid)
        if why:
            print(f"atlas stop: {place.root}: {why}", file=sys.stderr)
            return 1
    elif (link := connect_daemon(place, "stop")) is None:
        print(f"{place.root}: not running.")
        return 0
    for _ in range(600):
        if (read_descriptor(place.index) or {}).get("instance_id") != link[1]["instance_id"]:
            print(f"{place.root}: stopped.")
            return 0
        time.sleep(0.1)
    print(f"{place.root}: still finishing an index update; it stops when that is done.")
    return 1
