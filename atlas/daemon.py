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

A new index that is to use an ONNX model is first built with the hashing encoder, which takes seconds, and served. One
background thread then builds the ONNX index in memory from the very same files. The writer publishes it, if nothing it was
made from has changed: HASH_READY -> ENRICHING -> COMMITTING -> ONNX_READY. An edit throws it away and it is begun again.
"""
from __future__ import annotations

import bisect, collections, contextlib, copy, gc, hashlib, itertools, json, os, queue, re, socket, socketserver, subprocess, sys
import threading, time, traceback, uuid
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import TYPE_CHECKING, Any, BinaryIO, Callable, Iterable, Iterator, Mapping, NamedTuple
from xml.etree import ElementTree

import atlas  # its submodules load on first use, so `atlas status` and `atlas stop` never import NumPy
from . import nli_worker
from .mcp_living import (LOCK_HELD_EXIT, MAX_TEXT_BYTES, LivingSession, Place, absolute_model_paths, connect_daemon,
                         ensure_daemon, modality_of, parse_place, read_descriptor)
from .mcp_orient import AtlasBackend, LoopbackServer, _NoEncoder, read_hello, serve_frames
from .traces import MAX_LOCATORS, ChangeJournal, Generation, TraceStore, _require, _Sidecar, make_ptr_id
from .worker_sup import WorkerSupervisor

if TYPE_CHECKING:  # it loads NumPy: the functions that need it import it
    from .tensions import TensionStore, _Source

DRAIN_S, QUIET_EVERY_S, MIN_SIGNAL, UTC = 10.0, 3600.0, 1e-3, "%Y-%m-%dT%H:%M:%SZ"
MAX_INLINE_BYTES = 512 * 1024  # of changed files searched for relationships before they are published; about a second
FIRST_PREVIEW_BYTES = 256 * 1024  # of text files whose previews a first index waits for
TRACE_WAIT_S, OPENED_WAIT_S = 30.0, 0.25  # for the writer to record a trace, and to note that a source was opened
REST = 10  # after re-reading every file, leave that alone for this many times as long as it took
PREVIEW_CHARS, SCOPE_CHARS = 108, 48
NLI_MODULE = "atlas.nli_worker"
BATCH_PAIRS, BATCH_CHARS, PASSAGE_BYTES = 16, 40_000, 4096  # one scoring job; the most sent of one passage
MAX_EXTRACTS, MAX_EXTRACT_BYTES, MAX_ONE_EXTRACT = 32, 8 * 1024 * 1024, 2 * 1024 * 1024  # opened documents kept as text
MAX_SAMPLES = 5  # names of files that are too large, in the overview
ENCODE_BATCH, ENCODE_ROOM = 16, 64 * 1024 * 1024  # texts handed to the encoder together; memory that must be free before each run
RETRY_ENCODING_S = 60.0, 3600.0  # after an ONNX index could not be built: the first wait, and the longest
MAX_SEEDS, MAX_SCORED, MIN_SIMILARITY, MIN_SCORE = 256, 64, 0.5, 0.5  # pairs looked for and scored per generation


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

    def line_count(self, source_id: str, file_sha256: str) -> int | None:
        return self.line_counts.get((source_id, file_sha256))


_SPACE = re.compile(r"[\s\x00-\x1f\x7f-\x9f\u200b-\u200f\u2028-\u202e\u2060-\u2069\ufeff]+")  # and invisible controls
_TITLE = re.compile(r"^(?:#{1,6}[ \t]+|title:[ \t]*)([^\n]*\w[^\n]*)", re.I | re.M)
_FIRST_LINE = re.compile(r"^([^\n]*[^\W\d_]{3}[^\n]*)", re.M)


def _one_line(texts: Iterable[str], cap: int, source_id: str = "") -> list[str]:
    """Each text on one line of at most `cap` characters, redacted again: joining lines can complete a credential."""
    from ._open_guard import redact_text_for_delivery

    line = lambda t: redact_text_for_delivery(_SPACE.sub(" ", t).strip(), source_id=source_id)
    cut = lambda t: t if len(t) <= cap else t[:cap - 1].rstrip()
    full = [line(t) for t in texts]
    lines = [cut(t) for t in full]
    while lines and (clean := [cut(line(t)) for t in atlas.chunk.redact_source_bytes_v3("\n".join(lines).encode())[0].decode().split(
            "\n")]) != lines:
        lines = clean
    return [t if len(f) <= cap else t[:cap - 1] + "\u2026" for t, f in zip(lines, full)]


def _path_scope(source_id: str) -> str:
    return source_id if len(source_id) <= SCOPE_CHARS else "\u2026" + source_id[1 - SCOPE_CHARS:]


class PreviewTable(_Sidecar):
    """What `Bundle.previews` and `Bundle.scopes` are made from, saved so that a restart does not read every file again.
    `sources` maps a source to [file sha256, extractor spec, first unit id, title, one preview per unit, lines or None, of a
    Word file the locators in `Bundle.withheld`, else None]. Previews that another version of the guard let through are not
    used: their files are read again."""
    FILENAME, SCHEMA, _SAVED = "previews.v1.json", "atlas.previews.v2", ("sources", "preview_guard_version")

    def __init__(self, generation: Generation):
        from ._open_guard import GUARD_VERSION

        super().__init__(generation)
        self.sources: dict[str, list[Any]] = {}
        self.preview_guard_version = GUARD_VERSION

    def _restore(self, doc: Mapping[str, Any]) -> None:
        _require(doc.get("preview_guard_version") == self.preview_guard_version, "guard_mismatch")
        for sid, (sha, spec, first, title, texts, lines, withheld) in doc["sources"].items():
            _require(all(isinstance(t, str) for t in (sha, spec, title, *texts)) and type(first) is int
                     and len(title) <= SCOPE_CHARS and all(len(t) <= PREVIEW_CHARS for t in texts)
                     and (lines is None or type(lines) is int and lines >= 0)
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


class _Extract(NamedTuple):
    """The verified text of one PDF or Word file: its parts joined as they were when it was searched for secrets."""
    joined: bytes
    parts: tuple[tuple[str, int, int], ...]  # (locator, start, end) in `joined`
    secrets: tuple[tuple[int, int], ...]
    withheld: frozenset = frozenset()  # the parts of which nothing is given

    @property
    def size(self) -> int:
        """Bytes it is counted as: its text, and about what Python needs for the rest."""
        return len(self.joined) + sum(len(at) + 200 for at, _, _ in self.parts) + 120 * (
            len(self.secrets) + len(self.withheld))


class _Extracts:
    """The documents opened last, in memory only. The limits are on what is kept here, not on what the process uses. Only the
    PDF thread touches it, and what it returns is checked again each time: see `Daemon.derived_part`."""

    def __init__(self) -> None:
        self._kept: collections.OrderedDict[tuple[str, str, str], _Extract] = collections.OrderedDict()
        self.size = 0

    def __len__(self) -> int:
        return len(self._kept)

    def get(self, key: tuple[str, str, str]) -> _Extract | None:
        if (found := self._kept.get(key)) is not None:
            self._kept.move_to_end(key)
        return found

    def put(self, key: tuple[str, str, str], extract: _Extract) -> None:
        if extract.size > MAX_ONE_EXTRACT or key in self._kept:
            return
        while self._kept and (len(self._kept) >= MAX_EXTRACTS or self.size + extract.size > MAX_EXTRACT_BYTES):
            self.size -= self._kept.popitem(last=False)[1].size
        self._kept[key], self.size = extract, self.size + extract.size

    def clear(self) -> None:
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
    """The text of a PDF or Word file, part by part, naming the file it was made from."""
    e = atlas.extract
    return (e.extract_pdf if atlas.chunk.container_kind(sid) == "pdf" else e.extract_docx)(raw)


_REVISION = re.compile(r"<(?:[^\s<>/:]+:)?(?:ins|del)[\s/>]")  # a tag that may record a change


class _Run(NamedTuple):
    """A stretch of the text of a Word file."""
    paragraph: int  # it is in
    begun: int  # the paragraph begun last, by which a change is placed: another one if a text box came between
    change: int  # the number of the change it belongs to, else 0
    inserted: bool
    deleted: bool
    extracted: bool  # does `extract_docx` give it
    text: str


class _RunReader:
    """An XML parser target: all text of a Word file, also what was deleted, and never a tree."""

    def __init__(self) -> None:
        self.runs: list[_Run] = []
        self.path: list[str] = []
        self.paragraphs: list[int] = []  # those that are open
        self.changes: list[tuple[str, int]] = []  # those that are open: (what, number)
        self.begun, self.changed, self.text = -1, 0, ""

    @staticmethod
    def _name(tag: str) -> str:
        from .tensions import _W_SPACES

        return next((tag[len(space):] for space in _W_SPACES if tag.startswith(space)), "")

    def start(self, tag: str, _attrs: Mapping[str, str]) -> None:
        self.path.append(tag)
        self.text, name = "", self._name(tag)
        if name == "p":
            self.begun += 1
            self.paragraphs.append(self.begun)
        elif name in ("ins", "del"):
            self.changed += 1
            self.changes.append((name, self.changed))

    def data(self, data: str) -> None:
        self.text += data

    def end(self, tag: str) -> None:
        self.path.pop()
        name = self._name(tag)
        if name == "p":
            self.paragraphs.pop()
        elif name in ("ins", "del"):
            self.changes.pop()
        elif text := {"t": self.text, "delText": self.text, "tab": "\t", "br": "\n"}.get(name, ""):
            kinds, last = {kind for kind, _ in self.changes}, max(self.begun, 0)
            extracted = bool(name != "delText" and "del" not in kinds and self.paragraphs and self.path[-1] == atlas.extract._W + "r")
            if extracted or name in ("t", "delText"):  # a tab stop of a paragraph's layout is no text
                self.runs.append(_Run(self.paragraphs[-1] if self.paragraphs else last, last, self.changes[-1][1] if self.changes else 0,
                                      "ins" in kinds, "del" in kinds, extracted, text))
        self.text = ""


class _Judged(NamedTuple):
    joined: bytes  # the text of a document as it is searched for secrets
    begins: Mapping[str, int]  # locator of a part -> where it begins there
    secrets: tuple[tuple[int, int], ...]
    withheld: frozenset  # the locators of the parts of which nothing is given


def _judge(sid: str, raw: bytes, segments: Any) -> _Judged:
    """Find the secrets of a document. Every change of a Word file is told by itself, so a credential must not be told in parts
    either: one that is whole only before the changes, or only when what was deleted is read together with what is there. All
    of a paragraph that has a part of a credential is withheld."""
    from ._open_guard import _coalesce, scan_secret_byte_intervals, scan_secret_char_intervals

    joined, offsets = atlas.chunk.derived_logical_document(segments)
    begins, secrets = {part.locator: at for part, at in zip(segments, offsets)}, scan_secret_byte_intervals(joined, source_id=sid)
    if atlas.chunk.container_kind(sid) != "docx":
        return _Judged(joined, begins, secrets, frozenset())
    withheld = {part.locator for part, at in zip(segments, offsets) if any(a < at + len(part.utf8_bytes) and at < b for a, b in secrets)}
    text = atlas.extract._decode_docx_xml(atlas.extract._read_docx_part(raw)[0])
    if not _REVISION.search(text):
        return _Judged(joined, begins, secrets, frozenset(withheld))
    parser = ElementTree.XMLParser(target=(reader := _RunReader()))
    parser.feed(text)
    parser.close()
    runs = sorted(reader.runs, key=lambda run: run.paragraph)  # one paragraph after the other, as they are extracted
    found, size, places = list(secrets), collections.Counter(), {}  # size: of the extracted text of a paragraph so far
    for n, run in enumerate(runs):
        if run.extracted and (at := begins.get(f"docx:para={run.paragraph}")) is not None:
            places[n] = at + size[run.paragraph]
            size[run.paragraph] += len(run.text.encode())
    if any(size[int(part.locator.rpartition("=")[2])] != len(part.utf8_bytes) for part in segments):
        raise ValueError("the changes cannot be placed in the extracted text")
    for reads, apart in ((lambda run: True, False), (lambda run: not run.inserted, False), (lambda run: run.change, True)):
        chosen, starts, pieces, length = [n for n, run in enumerate(runs) if reads(run)], [], [], 0
        for before, n in zip([None, *chosen], chosen):  # `apart`: every change by itself, as it is told
            if before is not None:
                pieces.append("\n\n" if runs[n].paragraph != runs[before].paragraph else
                              "\n" if apart and runs[n].change != runs[before].change else "")
                length += len(pieces[-1])
            starts.append(length)
            pieces.append(runs[n].text)
            length += len(pieces[-1])
        for a, b in scan_secret_char_intervals("".join(pieces), source_id=sid):
            for i in range(max(bisect.bisect_right(starts, a) - 1, 0), bisect.bisect_left(starts, b)):
                n, run = chosen[i], runs[chosen[i]]
                first, last = max(a - starts[i], 0), min(b - starts[i], len(run.text))
                if first < last:  # else it only touches what separates two of them
                    withheld |= {f"docx:para={run.paragraph}", f"docx:para={run.begun}"}
                    if n in places:
                        start = places[n] + len(run.text[:first].encode())
                        found.append((start, start + len(run.text[first:last].encode())))
    return _Judged(joined, begins, _coalesce(found), frozenset(withheld))


class _Texts(_Files):
    """The text of the PDF and Word files among the indexed files, each read and extracted when it is asked for."""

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


def _similar_pairs(pin: Any, first: Iterable[str]) -> list[tuple[int, int]]:
    """Unit ids of the most similar passages of different prose files (text, PDF or Word), what is worth scoring: pairs
    that touch a source in `first`, then the others, the most similar leading. Each of up to `MAX_SEEDS` passages gives
    its nearest one. The pin's own scores rank them. They are relative to the corpus mean, which sets all passages of a
    small folder apart, so whether two passages are close at all is judged by their vectors as encoded."""
    import numpy as np

    names, first, raw = pin._src_names, set(first), pin._generation._X
    prose = np.array([modality_of(s) in ("text", "pdf") for s in names] or [False])
    at = np.flatnonzero(prose[pin._pos_src_idx] & pin._pos_safe_mask) if len(pin._pos_src_idx) else np.empty(0, int)
    source, text = pin._pos_src_idx[at], pin.p_sha[pin.active_ids[at]]
    leading = np.array([s in first for s in names] or [False])[source] if at.size else at.astype(bool)
    found: dict[tuple[int, int], tuple[bool, float]] = {}
    for i in np.argsort(~leading, kind="stable")[:MAX_SEEDS]:
        scores = np.where((source == source[i]) | (text == text[i]), -1.0, pin.score_dense(pin.z_matrix[at[i]], pos_ids=at))
        j = int(np.argmax(scores))
        pair = tuple(sorted((int(pin.active_ids[at[i]]), int(pin.active_ids[at[j]]))))
        a, b = (raw[u].astype(np.float64) for u in pair)
        if scores[j] > -1.0 and a @ b >= MIN_SIMILARITY * np.linalg.norm(a) * np.linalg.norm(b) > 0:
            found[pair] = not (leading[i] or leading[j]), -float(scores[j])
    return sorted(found, key=lambda pair: (found[pair], pair))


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


class _Wake(threading.Event):
    """Set to have the folder checked now. That also ends the writer's wait for something to do."""

    def __init__(self, requests: queue.SimpleQueue):
        super().__init__()
        self._requests = requests

    def set(self) -> None:
        super().set()
        self._requests.put(None)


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
        if hello:
            daemon.ready.wait(1.0 if hello.get("op") == "status" else 0.0)  # a small folder is indexed by then
            conn.sendall(json.dumps({"auth": "ok", "instance_id": daemon.instance_id, "corpus_root": str(daemon.root),
                                     "index_dir": str(daemon.index), "status": daemon.status()}).encode() + b"\n")
        if hello.get("op") == "stop":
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
    def __init__(self, place: Place, options: Mapping[str, Any]):
        (self.root, self.index), self.options = place, options
        self.poll_s, self.reconcile_every = options["poll_s"], options["reconcile_every"]
        self.token, self.instance_id = os.urandom(32).hex(), str(uuid.uuid4())
        self.fence, self.gate, self.clients = threading.RLock(), _Admission(), set()
        self.ready, self.stopping = threading.Event(), threading.Event()
        # What other threads want recorded, in order: (what to do, the future of its result). None only ends a wait.
        self.requests: queue.SimpleQueue = queue.SimpleQueue()
        self.wake, self.desk, self.accepting = _Wake(self.requests), threading.Lock(), False
        self.writer: int | None = None  # the thread that indexes
        self.pdf: Any = None  # the one PyMuPDF thread, while `run` is running
        self.bundle: Bundle | None = None
        self.steps: list[tuple] = []  # the published generation, then every one since: (generation, census, active units)
        self.mapped, self.built = True, False  # does the index serve from its files; was it first built by this process
        self.atlas = self.encoder = self.manifest_stat = self.last_quiet = None
        self.policy, self.read_only, self.notices, self.sidecars = True, False, [], {}
        self.extracts = _Extracts()
        self.line_counts: dict[tuple[str, str], int] = {}  # of the files being served, and of those read since
        self.skipped: dict[str, Any] = {}  # what the last look at the folder left out
        self.state, self.detail, self.last_sync, self.last_tick = "starting", "", "", 0.0
        self.stats: dict[str, tuple[int, int]] = {}  # source_id -> (mtime_ns, size) when last read
        self.retry: set[str] = set()  # sources to read again whatever their stat says
        self.encoder_mode, self.encoder_reason, self.looked = "", "the index has not been opened yet", 0.0
        # Read while indexing and used by the next bundle, so that no file is read twice.
        self.fresh: dict[str, tuple] = {}  # source_id -> (file sha256, title, [(span sha256, preview) per unit], withheld)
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
        self.backfilled: Generation | None = None
        self.rest_until = 0.0
        self.pairs: tuple[Generation | None, list] = None, []  # the generation, and its pairs still to score
        self.scored: set[tuple[int, int]] = set()  # an edited file gets new unit ids, so its pairs are new
        self.asked = 0  # how many sources were waiting to be read again when quiet work began
        self.job: tuple | None = None  # (its future, what it was given to vouch for, edge id -> (pair, its two ends))
        self._worker_sup = WorkerSupervisor()
        # The ONNX index that is to replace the one being served, which was built to answer sooner.
        self.chosen: dict[str, Any] = {}  # the content of living.v1.json
        self.target: Any = None  # the encoder it is to have; None when there is nothing to replace
        self.encoding: _Encoding | None = None
        self.replacement: Generation | None = None  # the generation that it became
        self.encode_after, self.encode_wait, self.encode_note = 0.0, RETRY_ENCODING_S[0], ""
        self.final_flush_done, self.final_flush_error = False, ""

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
        shown = {"gen_cursor": b.cursor, "files": sum(b.modalities.values()), "coverage_gaps": b.coverage} if b else {}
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
                     session: str = "") -> dict[str, Any]:
        """Record one event and return its receipt once it is on disk. A receipt that says `unverified` or `duplicate`
        changed nothing. TimeoutError when the writer stayed busy: then it was not recorded and will not be."""
        def act() -> dict[str, Any]:
            traces = copy.deepcopy(self.bundle.traces)  # readers keep the old store until this one is on disk
            receipt = traces.record(kind, refs, event_id=event_id, gen_cursor=cursor, summary=summary, session=session)
            if receipt["status"] == "recorded":
                traces.save(self.index)
                with self.fence:
                    self.bundle = self.bundle._replace(traces=traces)
            return receipt

        job = self._ask(act)
        try:
            return job.result(TRACE_WAIT_S)
        except TimeoutError:
            if job.cancel():
                raise
            return job.result()  # it had just begun

    def buffer_coaccess(self, gen: Generation, source_id: str, session: str = "") -> bool | None:
        """Remember, in memory, that `session` opened a source of `Bundle.generation` and saw it verified. False if that
        is no longer the generation being served. Call it only for an `atlas_open` that succeeded. None when the writer is
        busy: it is noted later, but still before anything this session asks to have recorded after it."""
        try:
            job = self._ask(lambda: self.bundle is not None and self.bundle.traces.buffer_coaccess(gen, source_id, session=session))
            return job.result(OPENED_WAIT_S)
        except TimeoutError:
            return None
        except ConnectionAbortedError:
            return False

    def _keep_coaccess(self) -> None:
        """Save what is still buffered. The last thing the writer does."""
        if self.bundle is not None:
            traces = copy.deepcopy(self.bundle.traces)
            if traces.flush_coaccess(self.bundle.generation, self.bundle.pin.source_obs):
                traces.save(self.index)

    def derived_part(self, raw: bytes, p: Any, generation: Generation) -> tuple[bytes, int, tuple]:
        """Runs on `self.pdf`. The whole page or paragraph that a pointer of `generation` is in, where it begins in the text of
        its document, and the secrets of that text; a part that is withheld is one from end to end. A document read lately is not
        extracted again, but everything the pointer says of it is checked again, against the bytes just read."""
        e, refuse = atlas.extract, atlas.extract.SpanVerificationError
        raw, container, _ = e._check_identity(raw, p.file_sha256, p.locator)
        spec = e.spec_sha256(e.pdf_extractor_spec() if container == "pdf" else e.docx_extractor_spec())
        if p.extractor_spec_sha256 != spec:
            raise refuse("extractor_spec_mismatch")
        served = lambda: self.bundle is not None and self.bundle.generation == generation
        key = p.source_id, p.file_sha256, spec
        if (found := self.extracts.get(key)) is not None:
            if not served():
                raise refuse("stale_generation")
        else:
            try:
                extracted = (e.extract_pdf if container == "pdf" else e.extract_docx)(raw)
            except e.ContainerExtractionError as exc:
                raise refuse("extraction_failed", exc.reason) from exc
            if (extracted.file_sha256, extracted.extractor_spec_sha256) != key[1:]:
                raise refuse("extraction_failed", "re-extraction identity drifted")
            text = _judge(p.source_id, raw, extracted.segments)
            found = _Extract(text.joined, tuple((part.locator, at, at + len(part.utf8_bytes)) for part in extracted.segments
                                                for at in [text.begins[part.locator]]), text.secrets, text.withheld)
            if served():  # else what was read may already be out of date
                self.extracts.put(key, found)
        if len(places := [(start, end) for at, start, end in found.parts if at == p.locator]) != 1:
            raise refuse("locator_duplicate" if places else "locator_missing")
        [(start, end)] = places
        e._check_span(part := found.joined[start:end], p.utf8_start, p.utf8_end, p.derived_span_sha256)
        return part, start, ((start, end),) if p.locator in found.withheld else found.secrets

    def _open_index(self) -> None:
        from . import __main__ as cli
        saved, manifest = self.index / "living.v1.json", self.index / "manifest.json"
        chosen = json.loads(saved.read_bytes()) if saved.exists() else {}  # what a later automatic start must repeat
        chosen.update({k: v for k in ("containers", "encoder", "onnx_model") if (v := self.options[k]) is not None})
        if chosen.get("onnx_model"):
            chosen.setdefault("encoder", "onnx")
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
            except (OSError, ValueError) as exc:
                wanted, why = None, f"{exc}"
            if wanted is not None and wanted.onnx_model:
                self.target, self.encoder_reason = wanted, "until the ONNX index is built"
            else:  # it is built once the model is back
                self.notices = [f"The ONNX index was not finished and its model is missing ({why[:200]}). Search is by words."]
        elif spec.encoder_mode == "hash" and chosen.get("encoder") == "onnx":
            self.notices = ["Built without the ONNX model, so it is not used. To search by meaning, use a new --index."]
        encoder = _NoEncoder() if self.read_only else atlas.embed.make_living_onnx_encoder(spec) if spec.onnx_model else (
            cli._infer_encoder_from_manifest(self.index, None, device="cpu", meta=meta))
        self.atlas = atlas.Atlas.load(self.index, encoder, mmap=True, load_dense=not self.read_only)
        self.encoder = encoder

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
        step = Generation.of(pin), pin.source_obs, pin.active_set
        self.steps = [*(s for s in self.steps if s[0] != step[0]), step]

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
        return self.steps[-1][0] == committed

    def _stat(self, path: str | Path) -> tuple[int, int] | None:
        with contextlib.suppress(OSError):
            st = os.stat(self.root / path)
            return st.st_mtime_ns, st.st_size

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
            if kind == "pdf":  # only its text is searched; of a Word file the tracked changes too
                size = 0
            if kind and size <= self.room:
                with contextlib.suppress(ValueError, RuntimeError):  # encrypted, damaged, or no extractor is installed
                    text = _extract(sid, raw)  # of a PDF, what was just made of it for the index
                    size += sum(len(part.utf8_bytes) for part in text.segments)
            if size <= self.room:  # else quiet time searches it
                self.room -= size
                if kind != "pdf":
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

    def _preview(self, sid: str, raw: bytes) -> None:
        """Cut the file as the engine does and keep the start of each redacted unit; `_table` matches them by digest."""
        from ._open_guard import is_secret_path

        if atlas.snapshot.is_withheld_path(sid) or is_secret_path(sid):
            return
        sizes = {k: getattr(self.atlas.snapshot, k) if self.atlas else atlas.snapshot._CHUNK_CONFIG_DEFAULTS[k]
                 for k in ("min_bytes", "max_bytes", "overlap_bytes")}
        units = atlas.snapshot._stage_source(sid, raw, tokenizer_version=atlas.chunk.TOKENIZER_VERSION_V3,
                                             include_containers=self.policy, previously_indexed=False, **sizes)[0]
        (texts, withheld), sha = self._guarded(sid, raw, units), self._count_lines(sid, raw)
        rule = _FIRST_LINE if atlas.chunk.container_kind(sid) else _TITLE if modality_of(sid) == "text" else None
        found = rule.search(texts[0]) if rule and units else None
        title = _one_line([found[1].rstrip("# \t\r\"'")] if found else [""], SCOPE_CHARS, sid)[0]
        self.fresh[sid] = sha, title, list(zip((u.sha256 for u in units), _one_line(texts, PREVIEW_CHARS, sid))), withheld

    def _guarded(self, sid: str, raw: bytes, units: list[Any]) -> tuple[list[str], list[str] | None]:
        """The text of each unit without what the guard finds in the whole file, or in the whole text of a document; and of a
        Word file the paragraphs that are withheld."""
        from ._open_guard import scan_secret_byte_intervals

        base, withheld = {"": 0}, None
        if units and units[0].kind == "derived":
            if (text := self.texts.get(sid)) is None or text.file_sha256 != units[0].file_sha256:
                text = _extract(sid, raw)
            _, base, secrets, found = _judge(sid, raw, text.segments)
            withheld = sorted(found) if atlas.chunk.container_kind(sid) == "docx" else None
        else:
            secrets = scan_secret_byte_intervals(raw, source_id=sid)
        if not secrets:
            return [u.text for u in units], withheld
        ends, texts = [b for _, b in secrets], []
        for u in units:
            start = base[u.locator] + u.byte_start
            size, text = u.byte_end - u.byte_start, bytearray(u.text.encode("utf-8", "surrogatepass"))
            for a, b in itertools.takewhile(lambda s: s[0] < start + size, secrets[bisect.bisect_right(ends, start):]):
                if len(text) != size:  # not UTF-8: where in the text it is cannot be told
                    text = bytearray()
                    break
                a, b = max(a - start, 0), min(b - start, size)
                text[a:b] = b" " * (b - a)
            texts.append(text.decode("utf-8", "replace"))
        return texts, withheld

    def _sync(self, stats: dict[str, tuple[int, int]], failed: list[str], only: set[str], tried: set[str]) -> None:
        census = {} if self.atlas is None else self.atlas.snapshot.source_census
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
            built.save(self.index, expected_manifest_token=atlas.engine._ABSENT_MANIFEST_TOKEN, before_replace=self._promise(built))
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
                if Generation.of(self.atlas.head().payload) != self.steps[-1][0]:
                    self._committed()
                if report.recommend_rotate:
                    self.atlas.maintain(rotate_epoch=True, persist_dir=self.index)
                    self._committed()
        self.stats, self.retry = stats, self.retry | unread
        if self.retry - tried:
            self.wake.set()

    def _coverage(self, census: Mapping[str, Any], stats: Mapping[str, Any]) -> dict[str, Any]:
        derived = [e for e in census.values() if e.get("kind") == "derived"]
        off = 0 if self.policy else sum(atlas.chunk.container_kind(s) is not None for s in stats)
        from ._open_guard import is_secret_path

        c = atlas.chunk
        large = sorted(s for s, (_, size) in stats.items() if modality_of(s) not in ("image", "audio", "video") and size > (
            MAX_TEXT_BYTES if c.container_kind(s) is None else c._MAX_CONTAINER_BYTES if self.policy else size))
        named = (s for s in large if not is_secret_path(s) and not atlas.snapshot.is_withheld_path(s))
        switch = ["PDF and Word files are switched off here. To add them: `atlas stop`, then `atlas start --containers`."]
        more = {"unextractable_documents": sum(e["container_status"] not in ("ok", "empty_container") for e in derived),
                "unreadable_files": len(self.retry), **self.skipped, "oversized_files_skipped": len(large),
                "oversized_samples": list(itertools.islice(named, MAX_SAMPLES)), "notices": self.notices + switch * bool(off),
                "media_not_indexed": dict(collections.Counter(m for s in stats if (m := modality_of(s)) in ("image", "audio", "video")))}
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
            sha, title, cut, withheld = self.fresh.get(sid, ("", "", (), None))
            if sha == same[0] and [d.encode() for d, _ in cut] == pin.p_sha[uids].tolist():
                table.sources[sid] = [*same, title, [text for _, text in cut], self.line_counts.get((sid, sha)), withheld]
            elif not atlas.snapshot.is_withheld_path(sid) and not is_secret_path(sid):
                self.unread.append(sid)
        self.line_counts.update({(sid, e[0]): e[5] for sid, e in table.sources.items() if e[5] is not None})
        self.line_counts = {(s, sha): n for (s, sha), n in self.line_counts.items() if (e := pin.source_obs.get(s)) and e[
            "content_sha256"] == sha}  # only of the files being served
        return table

    def _shown(self, table: PreviewTable, pin: Any) -> dict[str, Any]:
        units, sources = pin._generation.source_to_units, table.sources
        return {"line_counts": self.line_counts,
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

    def _step_details(self, was: tuple, now: tuple, pin: Any) -> dict[str, Any]:
        """The pointer ids a step retired and made current, and the changed pages or paragraphs of documents, for what can
        still be looked up: the bundle being replaced and the generation about to be served. A pointer opens only with the
        cursor being served, so those of an edit that a rotation followed are the ones that hold after the rotation."""
        from .tensions import MAX_INLINE_DOCS

        (from_, before, _), (_, after, _), old = was, now, self.bundle
        changed, removed = _changed(before, after)
        if len(changed) + len(removed) > MAX_INLINE_DOCS:
            return {}

        def units(source: Any, sid: str) -> list[int]:
            return [int(u) for u in source._generation.source_to_units.get(sid, ())]

        def ids(source: Any, generation: Generation, sid: str) -> Any:
            found = units(source, sid)
            return [make_ptr_id(generation.cursor, u) for u in found] if len(found) <= MAX_LOCATORS else "unknown"

        def parts(source: Any, sid: str) -> set[tuple[str, int, str]]:
            return {(p.locator, p.utf8_start, p.derived_span_sha256) for u in units(source, sid) for p in [source.pointers[u]]}

        final = {s for s in changed if pin.source_obs.get(s) == after[s]}  # not changed again by a later step
        more: dict[str, Any] = {"current_ptr_ids": {s: ids(pin, Generation.of(pin), s) for s in final}}
        if old is not None and old.generation == from_:
            more["retired_ptr_ids"] = {s: ids(old.pin, from_, s) for s in (*changed, *removed) if s in before}
            documents = [s for s in final if after[s].get("kind") == "derived" and before.get(s, {}).get("kind") == "derived"]
            differ = {s: sorted({p[0] for p in parts(old.pin, s) ^ parts(pin, s)}, key=lambda at: int(at.rpartition("=")[2]))
                      for s in documents}
            more["changed_locators"] = {s: found or "unknown" for s, found in differ.items()}
        return more

    def _publish(self, stats: Mapping[str, Any]) -> None:
        """Make the engine's committed generation visible, after the traces and history of every step to it are on disk."""
        from .tensions import TensionStore

        head, old = self.atlas.head(), self.bundle
        pin, census = head.payload, head.payload.source_obs
        coverage = self._coverage(census, stats)
        if old is not None and old.pin is pin:
            with self.fence:
                self.bundle = self.bundle._replace(coverage=coverage)
            return
        self._note()
        (first, *_), generation, reader = self.steps[0], self.steps[-1][0], copy.copy(self.atlas)
        reader._publication = atlas.custody.Publication(head)  # it never sees the writer's next generation
        reader.snapshot = pin._generation  # nor keeps alive what the writer decodes in its own snapshot
        atlas.engine._ensure_cartography(pin)
        reader._bm25_for(pin)._ensure_path_index(pin)
        full = not self.read_only  # an encoder that is not loaded leaves only word search
        backend = AtlasBackend(reader, evidence_set=True, lexical_only=not full, hybrid_bm25=full, folder_diversity=full,
                               fusion_mode="bounded_rrf" if full else "tail_lift")
        bridges = None if not full else AtlasBackend(reader, hybrid_bm25=True, lazy_anchors=True)
        digest = hashlib.sha256(f"containers={self.policy}".encode()).hexdigest()  # a new policy clears old traces
        modalities = dict(collections.Counter(modality_of(s) for s, safe in zip(pin._src_names, pin._src_safe_mask) if safe))
        tensions = TensionStore.load(self.index, first) if old is None else copy.deepcopy(old.tensions)
        known = PreviewTable.load(self.index, first) if old is None else self.table
        loaded = {"tensions": tensions.load_status, "previews": known.load_status}
        tensions, table = self._tensions(tensions, generation, self.steps[0][1], census), self._table(known, generation, pin)
        shown = self._shown(table, pin)
        details: list[dict[str, Any]] = []
        for was, now in itertools.pairwise(self.steps):
            try:
                details.append(self._step_details(was, now, pin))
            except Exception:  # noqa: BLE001 - the step is recorded with "unknown" details
                traceback.print_exc()
                details.append({})
        with self.fence:
            if old is None:  # a file that is damaged or belongs to another generation loads empty
                traces = TraceStore.load(self.index, first, policy_digest=digest)
                journal = ChangeJournal.load(self.index, first)
                self.sidecars = {"traces": traces.load_status, "journal": journal.load_status, **loaded}
                if journal.load_status != "ok" and not self.built:
                    journal.record_gap(first)
            else:
                traces, journal = copy.deepcopy((self.bundle.traces, self.bundle.journal))
                if generation == self.replacement and not journal.transitions:  # nothing has changed since the first index
                    journal = ChangeJournal(generation)
                traces.flush_coaccess(old.generation, old.pin.source_obs)  # it names sources of the old generation
            for ((_, before, _), (step, after, active)), more in zip(itertools.pairwise(self.steps), details):
                report = traces.on_corpus_delta(step, after, policy_digest=digest, active_unit_ids=active)
                journal.record_transition(step, before, after, report, **more)
            traces.save(self.index)
            journal.save(self.index)
            for store in (tensions, table):
                self._save_optional(store)
            net = journal.query_since()["summary"] or {"added": (), "modified": ()}
            changed = frozenset([*net["added"], *(m["source_id"] for m in net["modified"])])
            self.bundle = Bundle(pin, generation.cursor, traces, journal, coverage, modalities, changed, backend, bridges,
                                 generation, tensions, **shown, encoder_mode=self.encoder_mode, encoder_reason=self.encoder_reason)
        self.table, self.fresh, self.docs, self.texts, self.room = table, {}, {}, {}, MAX_INLINE_BYTES
        del self.steps[:-1], old
        gc.collect()

    def _save_optional(self, store: _Sidecar) -> None:
        """Save what quiet time can rebuild. If that fails the old file stays, and does not fit any later generation."""
        try:
            store.save(self.index)
        except (OSError, ValueError):
            traceback.print_exc()

    def _look(self) -> tuple[dict[str, tuple[int, int]], list[str]]:
        """The size and time of every file to index, and the folders and files that could not be examined."""
        failed: list[str] = []
        stats: dict[str, tuple[int, int]] = {}
        policy = atlas.chunk._ScanPolicy(self.root, ignore_dirs=atlas.chunk.DEFAULT_EXCLUDE_DIRS, exclude_paths=(self.index,))
        note = lambda exc, path: failed.append(os.path.relpath(path, self.root).replace(os.sep, "/"))
        excluded, ignored, folders = policy.excluded, 0, 0

        def counting(parts: tuple[str, ...], is_dir: bool, stack: Any) -> bool:
            nonlocal ignored, folders
            out = excluded(parts, is_dir, stack)
            if out and stack and not excluded(parts, is_dir, ()):  # nothing but a .gitignore leaves it out
                ignored, folders = ignored + 1, folders + is_dir
            return out

        policy.excluded = counting  # an ignored folder counts once: what is in it is not looked at
        for sid, _ in atlas.chunk._walk_policy_files(policy, self.root, note):
            if (seen := self._stat(sid)) is None:
                failed.append(sid)
            else:
                stats[sid] = seen
        unseen = atlas.__main__._error_protected(self.stats.keys() - stats.keys(), failed)
        stats.update({s: self.stats[s] for s in unseen})  # what could not be examined is not a deletion
        self.looked = time.monotonic()
        self.skipped = {"gitignored_files_skipped": ignored, "gitignored_skipped_incomplete": folders > 0}
        return stats, failed

    def _give_way(self) -> None:
        """End quiet work that has no result yet when the daemon is stopping or, looking as often as usual, a file changed.
        What other threads asked for meanwhile is done first."""
        self._serve_all()
        if self.stopping.is_set() or len(self.retry) > self.asked:  # or a tool just saw a file differ from the index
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
        stats, failed = self._look()
        if self.atlas is not None and self.manifest_stat != (now := self._stat(self.index / "manifest.json")):
            if self.atlas.refresh(self.index, allow_epoch_jump=True, allow_lineage_reset=True):
                self.ready.clear()  # another process saved the index: nobody is answered until it matches the folder
                self._cancel_scoring()
            self._note()
            self.manifest_stat, full = now, True
        diff = {s for s, st in stats.items() if self.stats.get(s) != st} | self.stats.keys() - stats.keys()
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
        self._publish(stats)
        self.stats, self.detail, self.last_sync = stats, "", time.strftime(UTC, time.gmtime())
        self.state = "read_only" if self.read_only else "watching"
        self.ready.set()
        return bool(diff)

    def _quiet(self) -> None:
        """Upkeep after a check that found no change. Each step does nothing unless it is due, and works on copies: it
        takes the lock only to compare the generation and publish. Failing or being interrupted costs only its result."""
        if self.last_quiet is None or time.monotonic() - self.last_quiet > QUIET_EVERY_S:
            self._fade()
        self.asked = len(self.retry)
        for step in (self._merge_scores, self._backfill, self._reconcile, self._start_scoring):
            try:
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

    def _backfill(self) -> None:
        """Read the files whose previews are missing: those of an index that some other command built. Once per generation."""
        seen = self.bundle
        if not self.unread or self.backfilled == seen.generation:
            return
        files = _Files(self, self.unread)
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
        table = self._table(self.table, seen.generation, seen.pin)
        self.backfilled = seen.generation
        if self._enrich(seen, table, **self._shown(table, seen.pin)):
            self.table, self.fresh = table, {}

    def _reconcile(self) -> None:
        """Read every file again for the relationships that an edit elsewhere can change."""
        seen, began = self.bundle, time.monotonic()
        if not seen.tensions.needs_reconcile or began < self.rest_until:
            return
        census, tensions = seen.pin.source_obs, copy.deepcopy(seen.tensions)
        try:
            files = _Files(self, (s for s in census if atlas.chunk.container_kind(s) != "pdf"))
            tensions.reconcile_full(files, _active(census), generation=seen.generation, extracted_text=_Texts(self, census))
        finally:
            self.rest_until = time.monotonic() + REST * (time.monotonic() - began)
        self._enrich(seen, tensions, tensions=tensions)
        gc.collect()

    def _nli_spec(self) -> dict[str, Any] | None:
        """Which model the scoring process will find, by the bytes of its files; None if there is none that can be read."""
        try:
            model = nli_worker.find_model()
            return model and nli_worker.compute_nli_model_spec(model.onnx, model.tokenizer, labels=model.fields)
        except (OSError, ValueError, LookupError):
            return None

    def _cancel_scoring(self) -> None:
        """End a scoring job whose files are being replaced, without waiting for its process to be gone. `_merge_scores`
        collects it later: until its future is done, it holds the one slot there is."""
        if self.job is not None and not self.job[0].done():
            self._worker_sup.cancel_and_reap(close=False, wait_s=0.0)

    def _endpoints(self, pin: Any, sources: Iterable[str]) -> dict[str, list[Any]]:
        return {s: [e["occurrence_id"], e["content_sha256"]] for s in sorted(sources) if (e := pin.source_obs.get(s))}

    def _start_scoring(self) -> None:
        """Hand the next few similar pairs of passages to the scoring process, without waiting for it."""
        from .tensions import _Source

        seen = self.bundle
        if self.job or self.encoding or self.read_only or seen.tensions.needs_reconcile or self.pairs == (seen.generation, []):
            return
        fresh = self.pairs[0] != seen.generation
        if fresh:
            self.pairs = seen.generation, []  # tried once, whatever comes of it
        if nli_worker.find_model() is None:
            return
        active = _active(seen.pin.source_obs)
        if fresh:
            self.scored = {pair for pair in self.scored if all(u in seen.pin.active_set for u in pair)}
            found = [pair for pair in _similar_pairs(seen.pin, seen.changed) if pair not in self.scored]
            self.pairs = seen.generation, found[:MAX_SCORED]
        if not self.pairs[1] or (spec := self._nli_spec()) is None:
            return
        todo, files, texts = self.pairs[1], _Files(self, active), _Texts(self, active)
        sources, batch, room = {}, {}, BATCH_CHARS
        while todo and len(batch) < BATCH_PAIRS:
            ends = []
            for p in (seen.pin.pointers[u] for u in todo[0]):
                try:
                    if (source := sources.get(sid := p.source_id)) is None:
                        kind = atlas.chunk.container_kind(sid)
                        source = sources[sid] = _Source(sid, None if kind else files[sid], kind, texts[sid] if kind else None)
                    if source.sha256 == active.get(p.source_id) and (end := _passage(source, p)):
                        ends.append(end)
                except InterruptedError:
                    todo[:0] = [pair for pair, _ in batch.values()]  # they were not sent
                    raise
                except (OSError, ValueError, LookupError, RuntimeError):  # unreadable now, or not text
                    pass
            if (size := sum(len(text) for _, text in ends)) > room:
                break
            pair = todo.pop(0)
            if len(ends) == 2:
                batch[f"p{len(batch)}"], room = (pair, ends), room - size
        if not batch:
            return
        custody = {"generation": list(seen.generation), "policy_version": seen.tensions.policy_version, "model_spec": spec,
                   "endpoint_shas": self._endpoints(seen.pin, {e["source_id"] for _, ends in batch.values() for e, _ in ends})}
        pairs = [{"edge_id": i, "premise": a[1], "hypothesis": b[1]} for i, (_, (a, b)) in batch.items()]
        future = self._worker_sup.try_start(NLI_MODULE, {"custody": custody, "pairs": pairs, "max_pairs": BATCH_PAIRS,
                                                         "clauses": True})  # whole passages, compared by their statements
        self.job = future, custody, batch
        future.add_done_callback(lambda _: self.wake.set())

    def _merge_scores(self) -> None:
        """Add the finished job's scores as candidates, if everything it was given is still what is being served and the
        model that gave them is, by its bytes, the one it was given and the one that is there now."""
        if self.job is None or not self.job[0].done():
            return
        (future, custody, batch), self.job = self.job, None
        result, spec = future.result(), custody["model_spec"]
        answer = result.payload or {}
        if result.status == "cancelled":  # files that were only touched leave the generation, and its pairs, as they were
            self.pairs[1][:0] = [pair for pair, _ in batch.values()]
            return
        if not result.ok or answer.get("status") != "ok" or answer.get("custody") != custody:
            print(f"atlas: scoring gave no result: {result.status} {answer.get('status')} {result.error}", file=sys.stderr)
            if "containment_error" == result.status or "unavailable" == answer.get("status"):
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
            self.scored.update(pair for pair, _ in batch.values())  # also those without comparable statements

    # --- replacing the index that was built to answer sooner ---

    def _cancel_encoding(self) -> None:
        if (job := self.encoding) is not None:
            job.cancelled.set()

    def _go_on(self, job: _Encoding) -> None:
        """Raise if `job` should end: before every file it reads, before every run of the model and before it is saved. The
        writer looks at the folder all the while and cancels it for an edit, a deletion or a file to read again."""
        now = self.bundle
        if (self.stopping.is_set() or job.cancelled.is_set() or now is None or now.generation != job.generation
                or self.policy != job.policy or self._stat(self.index / "manifest.json") != job.manifest_stat):
            raise InterruptedError("what it was made from has changed")
        atlas.ram_guard.admit_host_ram_allocation(ENCODE_ROOM, "encoding passages")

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
                return
            except InterruptedError:  # begun again after the next check that finds nothing new
                self.encode_after, self.encode_note = time.monotonic() + self.poll_s, "ready (lexical); the ONNX index is begun again"
            except Exception as exc:  # noqa: BLE001 - search by words goes on; it is tried again, ever more rarely
                traceback.print_exception(exc)
                self.encode_after, self.encode_wait = time.monotonic() + self.encode_wait, min(2 * self.encode_wait, RETRY_ENCODING_S[1])
                why = f"{exc}" if isinstance(exc, (OSError, RuntimeError)) else type(exc).__name__
                self.encode_note = f"ready (lexical); the ONNX index has to wait: {why}"[:200]
                if self.encoder is None:  # it failed after the swap: open what was saved at once
                    self.wake.set()
            finally:
                job.result, self.encoding = None, None
        if self.target is None or time.monotonic() < self.encode_after:
            return
        snap, promise = self.atlas.snapshot, self.chosen.get("provisional_onnx_target", {})
        if promise.get("lineage_id") != snap.lineage_id:  # another program put an index of its own here: it stays as it is
            self._nothing_to_replace("recorded in the index")
            return
        if self.retry:  # it could not be published: nobody knows what those files say
            self.encode_note = "ready (lexical); the ONNX index has to wait for files that cannot be read now"
            return
        job = _Encoding(self.bundle, dict(snap.source_census), self.policy, self.target, self.manifest_stat)
        job.thread = threading.Thread(target=self._encode, args=(job,), name="atlas-encode", daemon=True)
        self.encoding = job
        try:
            job.thread.start()
        except RuntimeError:  # no thread is available
            self.encoding, self.encode_after = None, time.monotonic() + self.encode_wait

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
            built.save(self.index, expected_manifest_token=job.token, before_replace=recheck)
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
        self.fresh = {**{s: (e[0], e[3], list(zip((d.decode() for d in old.pin.p_sha[units[s]].tolist()), e[4])), e[6])
                         for s, e in self.table.sources.items()}, **self.fresh}
        self._committed()
        self.replacement = self.steps[-1][0]
        if not self._reopen():
            self.ready.clear()
            self.manifest_stat = None
            self.wake.set()
            return
        self._publish(self.stats)

    def _end_encoding(self) -> None:
        """Before the last things are saved: the thread is gone, and so is what it made."""
        if self.search is not None:
            self.search[0].shutdown()
        if (job := self.encoding) is not None:
            job.cancelled.set()
            while not job.over.is_set():
                self._serve(0.05)
            job.thread.join()
            job.result, self.encoding = None, None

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
        ticks, wait = 0, 0.0
        self.writer, self.accepting = threading.get_ident(), True
        while not self.stopping.is_set():
            changed = False
            try:
                changed = self._tick(full=ticks % self.reconcile_every == 0)
                if self.bundle is not None and self.encoder is not None:
                    self._advance_encoding()
                if not changed and self.bundle is not None:
                    self._quiet()
            except (Exception, SystemExit) as exc:  # keep serving the last good generation and try again
                traceback.print_exc()
                self.state, self.manifest_stat = "failed" if self.bundle is None else "blocked", None
                self.detail = f"{exc}"[:200] if isinstance(exc, (OSError, RuntimeError)) else type(exc).__name__
                if self.bundle is not None:
                    self.ready.set()
            ticks, self.last_tick = ticks + 1, time.monotonic()
            wait = self.poll_s if changed or self.encoding or not wait else min(2 * wait, 12 * self.poll_s)  # 5 s -> 10 -> 20 -> 40 -> 60
            due = time.monotonic() + wait
            while not self.wake.is_set() and (left := due - time.monotonic()) > 0:
                self._serve(left)
            self.wake.clear()
            self._serve_all()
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
        lock, server, threads = os.open(self.index / "daemon.lock", os.O_RDWR | os.O_CREAT, 0o600), None, []
        try:
            if not atlas.snapshot._try_os_lock(lock):
                print(f"atlas: another process already serves {self.root}", file=sys.stderr)
                return LOCK_HELD_EXIT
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
                while not self._worker_sup.cancel_and_reap(close=True):  # its process is gone before the lock is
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
    options = [f"--{k.replace('_', '-')}={v}" for k in ("poll_s", "reconcile_every", "encoder", "onnx_model")
               if (v := getattr(args, k)) is not None]
    options += [] if args.containers is None else ["--containers" if args.containers else "--no-containers"]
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


def cmd_stop(argv: list[str]) -> int:
    place, _ = parse_place("stop", argv)
    if (link := connect_daemon(place, "stop")) is None:
        print(f"{place.root}: not running.")
        return 0
    for _ in range(600):
        if (read_descriptor(place.index) or {}).get("instance_id") != link[1]["instance_id"]:
            print(f"{place.root}: stopped.")
            return 0
        time.sleep(0.1)
    print(f"{place.root}: still finishing an index update; it stops when that is done.")
    return 1
