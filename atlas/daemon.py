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
own. Only one child runs at once, and the two kinds of work take turns. What was read of them is kept beside the index and
never becomes a part of it, so a change of nothing but such files makes no new generation: `media_rev` counts those.

A new index that is to use an ONNX model is first built with the hashing encoder, which takes seconds, and served. One
background thread then builds the ONNX index in memory from the very same files. The writer publishes it, if nothing it was
made from has changed: HASH_READY -> ENRICHING -> COMMITTING -> ONNX_READY. An edit throws it away and it is begun again.
"""
from __future__ import annotations

import bisect, collections, contextlib, copy, gc, hashlib, itertools, json, os, queue, re, socket, socketserver, subprocess, sys
import threading, time, traceback, uuid
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import TYPE_CHECKING, Any, BinaryIO, Callable, Collection, Iterable, Iterator, Mapping, NamedTuple
from xml.etree import ElementTree

import atlas  # its submodules load on first use, so `atlas status` and `atlas stop` never import NumPy
from . import _moonshine, media_obs, nli_worker
from .media_obs import MediaCensus, MediaObservationStore, MediaSource
from .mcp_living import (LOCK_HELD_EXIT, MAX_TEXT_BYTES, LivingSession, Place, absolute_model_paths, connect_daemon,
                         daemon_options, ensure_daemon, modality_of, parse_place, read_descriptor)
from .mcp_orient import AtlasBackend, LoopbackServer, _NoEncoder, read_hello, serve_frames
from .traces import MAX_LOCATORS, ChangeJournal, Generation, TraceStore, _require, _Sidecar, make_ptr_id
from .worker_sup import WorkerResult, WorkerSupervisor

if TYPE_CHECKING:  # it loads NumPy: the functions that need it import it
    from .tensions import TensionStore, _Source

DRAIN_S, QUIET_EVERY_S, MIN_SIGNAL, UTC = 10.0, 3600.0, 1e-3, "%Y-%m-%dT%H:%M:%SZ"
MAX_INLINE_BYTES = 512 * 1024  # of changed files searched for relationships before they are published; about a second
FIRST_PREVIEW_BYTES = 256 * 1024  # of text files whose previews a first index waits for
TRACE_WAIT_S, OPENED_WAIT_S = 30.0, 0.25  # for the writer to record a trace, and to note that a source was opened
REST = 10  # after re-reading every file, leave that alone for this many times as long as it took
PREVIEW_CHARS, SCOPE_CHARS = 108, 48
NLI_MODULE, MEDIA_MODULE = "atlas.nli_worker", "atlas.media_worker"
MAX_MEDIA_BYTES = 64 * 1024 * 1024  # of one image, sound, video or PDF: larger ones can be neither read nor shown
INLINE_MEDIA_BYTES, QUIET_MEDIA_BYTES = 64 * 1024 * 1024, 512 * 1024 * 1024  # digested before the list of them is published
SIGN_S = 5.0  # for the drawings of a page that is shown before it was read
MEDIA_TRIES, MAX_PDF_SCANS = 2, 32  # for a page or file that gave no result; PDFs whose search for secrets is remembered
MEDIA_WAIT_S, MAX_MEDIA_WAIT_S = 60.0, 3600.0  # before a file that could not be opened `MEDIA_TRIES` times is tried again
BATCH_PAIRS, BATCH_CHARS, PASSAGE_BYTES = 16, 40_000, 4096  # one scoring job; the most sent of one passage
SCORE_TRIES = 3  # for a scoring job whose process fails
MAX_EXTRACTS, MAX_EXTRACT_BYTES, MAX_ONE_EXTRACT = 32, 8 * 1024 * 1024, 2 * 1024 * 1024  # opened documents kept as text
MAX_SAMPLES = 5  # names of files that are too large, in the overview
WARM_ROOM = 256 * 1024 * 1024  # memory that must be free before the search model is loaded ahead of the first question
ENCODE_BATCH, ENCODE_ROOM = 16, 64 * 1024 * 1024  # texts handed to the encoder together; memory that must be free before each run
RETRY_ENCODING_S = 60.0, 3600.0  # after an ONNX index could not be built: the first wait, and the longest
MAX_SEEDS, MAX_SCORED, MIN_SIMILARITY, MIN_SCORE = 256, 64, 0.5, 0.5  # pairs looked for and scored per generation


class Speech(NamedTuple):
    """Where a recording is to be transcribed from, and where the window before that begins, if it was read."""
    start_sample: int
    context_sample: int | None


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


_OPENED = re.compile(
    r"(?<![A-Za-z0-9])(?:api[_-]?key[a-z0-9_-]{0,64}"
    r"|(?:(?:access|auth)[_-]?token|private[_-]?key|passw(?:or)?d|secret|token)(?:[_-][a-z0-9_-]{0,64})?)[\"']?"
    r"[ \t]{0,256}[:=]\s{0,256}([\"'])",
    re.I | re.A,
)
_CLOSED = {q: re.compile(rf"(?:\\.|[^\\{q}])*+{q}", re.S) for q in "\"'"}


def _left_open(raw: bytes) -> list[tuple[int, int]]:
    """The quoted credentials that go on after the line they begin on, up to where the quote is closed, else to the end. The
    guards know such a value only up to a number of lines, and take out its first line, without which nothing else shows it."""
    text, out, at = raw.decode("latin-1"), [], 0  # a character for each byte
    while (m := _OPENED.search(text, at)) is not None:
        closed = _CLOSED[m[1]].match(text, m.end())
        at = closed.end() if closed else len(text)
        if "\n" in text[m.end():at]:
            out.append((m.start(), at))
    return out


def _split_secrets(flat: list[str], source_id: str = "") -> list[list[tuple[int, int]]]:
    """For each text, which is on one line already, the byte ranges of it that either guard, the one for delivery or the one of
    the index, takes out of all of them joined to one line. A credential can be split between texts, and only this shows it."""
    from ._open_guard import _coalesce, scan_secret_byte_intervals

    sizes = [len(t.encode()) for t in flat]
    begins, joined = [0, *itertools.accumulate(size + 1 for size in sizes)], " ".join(flat).encode()
    found: list[tuple[int, int]] = []
    for a, b in _coalesce([*scan_secret_byte_intervals(joined, source_id=source_id), *atlas.chunk.redact_source_bytes_v3(joined)[1]]):
        if found and joined[found[-1][1]:a].isspace():  # the index takes out the words of a value and not what is between them
            a = found.pop()[0]
        found.append((a, b))
    cuts: list[list[tuple[int, int]]] = [[] for _ in flat]
    for a, b in found:
        for i in range(bisect.bisect_right(begins, a) - 1, len(flat)):
            if begins[i] >= b:
                break
            low, high = max(a - begins[i], 0), min(b - begins[i], sizes[i])
            if low < high:
                cuts[i].append((low, high))
    return cuts


def _cut_out(text: str, cuts: Iterable[tuple[int, int]]) -> str:
    raw, out, at = text.encode(), [], 0
    for a, b in cuts:
        out += [raw[at:a], b"[REDACTED]"]
        at = b
    return b"".join((*out, raw[at:])).decode()


def _untouched(flat: list[str], shown: list[str], cap: int, source_id: str = "") -> list[bool]:
    """Whether nothing is taken out of each text, which is on one line already, neither for delivery nor for the index: neither
    in what `_one_line` shows of it, nor behind that. `_split_secrets` looks at them together."""
    from ._open_guard import scan_secret_char_intervals

    indexed = atlas.chunk.redact_source_bytes_v3("\n".join(flat).encode())[0].decode().split("\n") if flat else []
    return [t == i and s == (t if len(t) <= cap else t[:cap - 1].rstrip() + "\u2026")
            and not scan_secret_char_intervals(t, source_id=source_id) for t, i, s in zip(flat, indexed, shown, strict=True)]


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


class _Extract(NamedTuple):
    """The verified text of one PDF or Word file: its parts joined as they were when it was searched for secrets."""
    joined: bytes
    parts: tuple[tuple[str, int, int], ...]  # (locator, start, end) in `joined`
    secrets: tuple[tuple[int, int], ...]
    withheld: frozenset = frozenset()  # the parts of which nothing is given
    pages: int = 0  # of a PDF, also those without text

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


def _similar_pairs(pin: Any, latest: Iterable[str], scored: Iterable[tuple[int, int]], below: int | None,
                   ) -> tuple[list[tuple[int, int]], tuple[tuple[int, int] | None, int | None]]:
    """Up to `MAX_SCORED` pairs of unit ids that are worth scoring: similar passages of different prose files (text, PDF or
    Word), none of them in `scored`. Each of up to `MAX_SEEDS` passages gives its nearest one. Pairs that touch a source in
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
    prose = np.array([modality_of(s) in ("text", "pdf") for s in names] or [False])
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
    new.source_index = {sid: set(ids) for sid, ids in store.source_index.items()}
    new.page_sig_hints = {sid: dict(sigs) for sid, sigs in store.page_sig_hints.items()}
    new.pixel_verdicts = {sid: [*entry[:2], dict(entry[2])] for sid, entry in store.pixel_verdicts.items()}
    return new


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
        self.backfilled: Generation | None = None
        self.rest_until = 0.0
        self.pairs: tuple[Generation | None, list] = None, []  # the generation, and its pairs still to score
        self.scored: set[tuple[int, int]] = set()  # an edited file gets new unit ids, so its pairs are new
        self.latest: frozenset[str] = frozenset()  # the sources that the last publication added or changed
        self.below: int | None = None  # the older passage whose turn to be scored ended last; those with lower ids follow
        self.turn: tuple[tuple[int, int] | None, int | None] = None, None  # the pair whose turn it is, and `below` after it
        self.score_fails = 0  # how often in a row the scoring process failed
        self.asked = 0  # how many sources were waiting to be read again when quiet work began
        self.job: tuple | None = None  # (its future, what it was given to vouch for, edge id -> (pair, its two ends))
        self.media_job: tuple | None = None  # (its future, what it was given to vouch for, the source, its page, None or `Speech`)
        self.spoke = False  # did the last media job transcribe; then others go first, so that neither waits for all of the other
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
        # The ONNX index that is to replace the one being served, which was built to answer sooner.
        self.chosen: dict[str, Any] = {}  # the content of living.v1.json
        self.target: Any = None  # the encoder it is to have; None when there is nothing to replace
        self.encoding: _Encoding | None = None
        self.replacement: Generation | None = None  # the generation that it became
        self.encode_after, self.encode_wait, self.encode_note = 0.0, RETRY_ENCODING_S[0], ""
        self.warm_due = False  # is the model of an index that was opened again still to be loaded before anyone asks
        self.warming: threading.Thread | None = None  # what loads it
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

    def derived_part(self, raw: bytes, p: Any, generation: Generation, following: Iterable[list] = (),
                     max_chars: int = 16000) -> tuple:
        """Runs on `self.pdf`. The whole page or paragraph that a pointer of `generation` is in, where it begins in the text of
        its document, and the secrets of that text; a part that is withheld is one from end to end. Then how many pages there
        are, and the eligible text and place of the parts of `following`, one list for each part, within `max_chars` altogether.
        Verification stops at the first blank, protected, unverifiable or non-fitting part. A document read lately is not extracted
        again, but everything the pointers say of it is checked again, against the bytes just read."""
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
                                                for at in [text.begins[part.locator]]), text.secrets, text.withheld,
                             extracted.total_pages or 0)
            if served():  # else what was read may already be out of date
                self.extracts.put(key, found)

        def part(q: Any) -> tuple[bytes, int, int]:
            if (q.file_sha256, q.extractor_spec_sha256) != key[1:]:
                raise refuse("extractor_spec_mismatch")
            if len(places := [(start, end) for at, start, end in found.parts if at == q.locator]) != 1:
                raise refuse("locator_duplicate" if places else "locator_missing")
            [(start, end)] = places
            e._check_span(text := found.joined[start:end], q.utf8_start, q.utf8_end, q.derived_span_sha256)
            return text, start, end

        (text, start, end), more = part(p), []
        if p.locator in found.withheld or any(a < end and start < b for a, b in found.secrets):
            following = ()
        room = max_chars - len(text.decode("utf-8"))
        for pointers in following:
            if room <= 0:
                break
            try:
                q = pointers[0]
                candidate, begins, finish = [part(unit) for unit in pointers][0]
            except refuse:
                break
            told = candidate.decode("utf-8")
            protected = q.locator in found.withheld or any(a < finish and begins < b for a, b in found.secrets)
            if not told.strip() or len(told) > room or protected:
                break
            more.append((candidate, begins))
            room -= len(told)
        return text, start, ((start, end),) if p.locator in found.withheld else found.secrets, found.pages, more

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
        self.encoder, self.warm_due = encoder, spec.encoder_mode == "onnx" and self.bundle is None

    def _warm_up(self) -> None:
        """Once an index that was opened again is served: load its search model on a thread of its own, so that the first
        question need not wait for it. Whatever keeps it from that, the first question loads the model as before."""
        if not self.warm_due or self.job or self.media_job or self.encoding:
            return
        self.warm_due, encoder = False, self.encoder
        if getattr(encoder, "_sess", None) is not None:  # an edit was encoded already
            return

        def load() -> None:
            try:
                if not self.stopping.is_set():
                    atlas.ram_guard.admit_host_ram_allocation(WARM_ROOM, "loading the search model")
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
        (texts, withheld, clean), sha = self._guarded(sid, raw, units), self._count_lines(sid, raw)
        rule = _FIRST_LINE if atlas.chunk.container_kind(sid) else _TITLE if modality_of(sid) == "text" else None
        found = rule.search(texts[0]) if rule and units else None
        flat = [_SPACE.sub(" ", t).strip() for t in texts]
        split = _split_secrets(flat, sid)
        safe = [_cut_out(t, cuts) for t, cuts in zip(flat, split, strict=True)]
        title = _SPACE.sub(" ", found[1].rstrip("# \t\r\"'")).strip() if found else ""
        title = _one_line([title if title and title in safe[0] else ""], SCOPE_CHARS, sid)[0]  # it can be a part of a credential
        shown = _one_line(safe, PREVIEW_CHARS, sid)
        clean = "".join("01"[c == "1" and ok and not cuts] for c, ok, cuts in zip(
            clean, _untouched(flat, shown, PREVIEW_CHARS, sid), split, strict=True))
        self.fresh[sid] = sha, title, list(zip((u.sha256 for u in units), shown)), withheld, clean

    def _guarded(self, sid: str, raw: bytes, units: list[Any]) -> tuple[list[str], list[str] | None, str]:
        """The text of each unit without what the guard finds in the whole file, or in the whole text of a document; of a Word
        file the paragraphs that are withheld; and for each unit "1" if nothing in it was found or withheld, else "0". The
        index has a guard of its own: what that took out of the whole file is missing in `u.text`, so a unit whose text is
        not byte for byte what the file says there, which it is not either where the file is no UTF-8, is "0" too."""
        from ._open_guard import _coalesce, scan_secret_byte_intervals

        whole, base, withheld, found = raw, {"": 0}, None, frozenset()
        if units and units[0].kind == "derived":
            if (text := self.texts.get(sid)) is None or text.file_sha256 != units[0].file_sha256:
                text = _extract(sid, raw)
            whole, base, secrets, found = _judge(sid, raw, text.segments)
            withheld = sorted(found) if atlas.chunk.container_kind(sid) == "docx" else None
        else:
            secrets = scan_secret_byte_intervals(raw, source_id=sid)
        secrets = _coalesce([*secrets, *_left_open(whole)])
        ends, texts, clean = [b for _, b in secrets], [], ""
        for u in units:
            start = base[u.locator] + u.byte_start
            size, text = u.byte_end - u.byte_start, bytearray(u.text.encode("utf-8", "surrogatepass"))
            passed = u.locator not in found and text == whole[start:start + size]
            for a, b in itertools.takewhile(lambda s: s[0] < start + size, secrets[bisect.bisect_right(ends, start):]):
                passed = False
                if len(text) != size:  # not UTF-8: where in the text it is cannot be told
                    text = bytearray()
                    break
                a, b = max(a - start, 0), min(b - start, size)
                text[a:b] = b" " * (b - a)
            texts.append(text.decode("utf-8", "replace"))
            clean += "01"[passed]
        return texts, withheld, clean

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
        switch = ["PDF and Word files are switched off here. To add them: `atlas stop`, then `atlas start --containers`."]
        more = {"unextractable_documents": sum(e["container_status"] not in ("ok", "empty_container") for e in derived),
                "unreadable_files": len(self.retry), **self.skipped, "oversized_files_skipped": len(large),
                "oversized_samples": list(itertools.islice(named, MAX_SAMPLES)), "notices": self.notices + switch * bool(off),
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
        self.line_counts.update({(sid, e[0]): e[5] for sid, e in table.sources.items() if e[5] is not None})
        self.line_counts = {(s, sha): n for (s, sha), n in self.line_counts.items() if (e := pin.source_obs.get(s)) and e[
            "content_sha256"] == sha}  # only of the files being served
        return table

    def _shown(self, table: PreviewTable, pin: Any) -> dict[str, Any]:
        from ._open_guard import is_secret_path

        units, sources = pin._generation.source_to_units, table.sources
        return {"line_counts": self.line_counts,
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
        if old is not None and old.pin is pin:
            coverage = self._coverage(census, stats, old.media_obs)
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
        media, store = (MediaCensus.load(self.index, first), MediaObservationStore.load(self.index, first)) if old is None else (
            old.media_census, old.media_obs)
        loaded |= {"media_census": media.load_status, "media_obs": store.load_status}
        media, store = self._moved_media(media, store, generation, census, stats, self.retry)
        coverage = self._coverage(census, stats, store)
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
            for sidecar in (tensions, table, media, store):
                self._save_optional(sidecar)
            net = journal.query_since()["summary"] or {"added": (), "modified": ()}
            changed = frozenset([*net["added"], *(m["source_id"] for m in net["modified"])])
            self.bundle = Bundle(pin, generation.cursor, traces, journal, coverage, modalities, changed, backend, bridges,
                                 generation, tensions, **shown, encoder_mode=self.encoder_mode, encoder_reason=self.encoder_reason,
                                 media_census=media, media_obs=store)
        if old is None or old.generation != generation:  # all commits since the last publication, however many
            self.latest = frozenset(_changed(self.steps[0][1], census)[0])
        self.table, self.fresh, self.docs, self.texts, self.room = table, {}, {}, {}, MAX_INLINE_BYTES
        self.page_sigs = {s: sigs for s, sigs in self.page_sigs.items() if media.is_active(*s[:3])}
        self.media_tries = collections.Counter({task: n for task, n in self.media_tries.items() if media.is_active(*task[0][:3])})
        self.media_waits = {s: wait for s, wait in self.media_waits.items() if media.is_active(*s[:3])}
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
        self._publish(stats)
        self.stats, self.detail, self.last_sync = stats, "", time.strftime(UTC, time.gmtime())
        self.state = "read_only" if self.read_only else "watching"
        self.ready.set()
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
        if self.last_quiet is None or time.monotonic() - self.last_quiet > QUIET_EVERY_S:
            self._fade()
        self.asked = len(self.retry)
        for step in (self._merge_scores, self._merge_media, self._backfill, self._reconcile, self._list_media, self._start_worker):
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
        """End the job whose files are being replaced, of either kind, without waiting for its process to be gone.
        `_merge_scores` or `_merge_media` collects it later: until its future is done, it holds the one slot there is."""
        if any(job is not None and not job[0].done() for job in (self.job, self.media_job)):
            self._worker_sup.cancel_and_reap(close=False, wait_s=0.0)

    def _endpoints(self, pin: Any, sources: Iterable[str]) -> dict[str, list[Any]]:
        return {s: [e["occurrence_id"], e["content_sha256"]] for s in sorted(sources) if (e := pin.source_obs.get(s))}

    def _start_worker(self) -> None:
        """Give the free slot to one job. Scoring and media take turns; when one has nothing to do, the other goes on. One that
        was turned away keeps its turn."""
        if self.job or self.media_job or self.encoding or self.read_only or self._is_warming():
            return
        kinds = [(self._start_scoring, True), (self._start_media, False)]  # and whose turn it is afterwards
        for start, media_next in reversed(kinds) if self.media_turn else kinds:
            if (begun := start()) is not False:
                self.media_turn = media_next if begun else self.media_turn
                return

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
        from .tensions import _Source

        seen = self.bundle
        if self.job or self.encoding or self.read_only or seen.tensions.needs_reconcile or self.pairs == (seen.generation, []):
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
        with self.media_file(sid) as (stream, size):
            if size > MAX_MEDIA_BYTES:
                raise OSError("too large")
            digest = hashlib.sha256()
            while part := stream.read(1 << 20):
                digest.update(part)
        return digest.hexdigest()

    def _list_media(self, room: int = 0) -> None:
        """Digest the media files that are new or changed, those listed before first, then those to digest again, the longest
        waiting first, and publish the list if it differs. After a check of the folder up to `room` bytes, but at least one file;
        in quiet time all of them, a part at a time, and a change of the folder comes first."""
        quiet, more = not room, True
        while more:
            seen, spent, more, order = self.bundle, 0, False, {s: n for n, s in enumerate(self.media_seen)}
            same = lambda s: self.media_seen.get(s, (None,))[0] == self.stats[s]
            waiting = [s for s, st in self.stats.items() if media_obs.media_modality(s) not in (None, "pdf")
                       and st[1] <= MAX_MEDIA_BYTES and (s in self.media_again or not same(s))]
            for sid in sorted(waiting, key=lambda s: (same(s), s not in seen.media_census.sources, order.get(s, 0), s)):
                if quiet:
                    self._give_way()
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
            if not self.media_due and all(s.modality == "pdf" or self.stats.get(sid, (0, MAX_MEDIA_BYTES + 1))[1] <= MAX_MEDIA_BYTES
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
        from .media_worker import stt_spec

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
                elif kind and st[1] <= MAX_MEDIA_BYTES:
                    then, sha = self.media_seen.get(sid, (None, ""))
                    if then == st and sha:
                        seen[sid] = sha, st[1]
                    else:
                        unread.append(sid)
            census.update(generation, seen, unread=unread)
            store.on_corpus_delta(generation, census, preserved=pending)
            store.retire_transcripts(stt_spec())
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
        """Serve `census` and `store`, both made from `seen`, once they are on disk. The generation stays what it is."""
        with self.fence:
            now = self.bundle
            if (now.generation, now.media_census, now.media_obs) != (seen.generation, seen.media_census, seen.media_obs):
                return False
            try:
                if census is not seen.media_census:
                    census.save(self.index)
                store.save(self.index)
            except (OSError, ValueError):
                traceback.print_exc()
                return False
            unread, coverage = self._unread_media(self.stats, store), {**now.coverage}
            coverage.pop("media_not_indexed", None)
            self.bundle = now._replace(media_census=census, media_obs=store,
                                       coverage={**coverage, **({"media_not_indexed": unread} if unread else {})})
            return True

    def _cancel_media(self) -> None:
        if self.media_job is not None:
            self._cancel_scoring()

    def _media_task(self, seen: Bundle) -> tuple[MediaSource, int | Speech | None] | None:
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
        """The next windows of a recording whose sound was located already, if there is a model to transcribe them."""
        from .media_worker import stt_spec

        census, store, spec = seen.media_census, seen.media_obs, stt_spec()
        for sid in sorted(store.transcript_progress):
            source = census.sources.get(sid)
            if source is None or (state := store.transcript_state(source)) is None or state["stt_spec"] != spec:
                continue
            task = source, Speech(state["next_sample"], state["context_sample"])
            if (state["next_sample"] < state["samples"] and self.media_tries[task] < MEDIA_TRIES and not self._waits(source)
                    and not atlas.chunk.standalone_file_excluded(sid)):
                return task if _moonshine.find_model()[0] == "ready" else None
        return None

    def _look_task(self, seen: Bundle) -> tuple[MediaSource, int | None] | None:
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
        """Hand one file or one page to the process that reads media, without waiting for it. Only one, so that even a slow
        computer finishes it in time. False if there is none or it could not be started, None if it was turned away."""
        from .media_worker import extractor_spec, stt_spec

        seen = self.bundle
        if self.media_job or self.encoding or self.read_only or (task := self._media_task(seen)) is None:
            return False
        source, page = task
        custody = {"generation": list(seen.generation), "media_rev": seen.media_census.media_rev,
                   "policy_digest": seen.media_obs.policy_digest, "extractor_spec": extractor_spec(), "stt_spec": stt_spec()}
        about = {**dict(zip(("source_id", "occurrence_id", "raw_sha256"), source)), "path": str(self.root / source.source_id)}
        if source.modality == "pdf":
            about |= {"pages": [], "signatures": True} if page is None else {"pages": [page]}
        elif isinstance(page, Speech):
            # After a failure only the next window, so that one that ends the process does not cost those before it.
            about |= {**page._asdict(), **({"windows": 1} if self.media_tries[task] else {})}
        kind = {"pdf": "pdf_pages", "image": "images", "audio": "audio_wavs", "video": "videos"}[source.modality]
        future = self._worker_sup.try_start(MEDIA_MODULE, {"custody": custody, kind: [about]})
        if self._refused(future):
            return None
        if future.done() and (result := future.result()).status == "start_failed":  # still due; meanwhile scoring may have the slot
            print(f"atlas: reading media could not be started: {result.error}", file=sys.stderr)
            return False
        self.media_job, self.spoke = (future, custody, source, page), isinstance(page, Speech)
        future.add_done_callback(self._wake_when_done)
        return True

    def _merge_media(self) -> None:
        """Keep what the finished job read, if everything it was given is still what is being served."""
        from .media_worker import extractor_spec, stt_spec

        if self.media_job is None or not self.media_job[0].done():
            return
        (future, custody, source, page), self.media_job = self.media_job, None
        result = future.result()
        answer = result.payload or {}
        if result.status in ("cancelled", "busy", "start_failed", "containment_error"):
            return  # it never ran to its end, which says nothing about the file: it is still due
        seen = self.bundle
        census, store = seen.media_census, seen.media_obs
        if (custody["generation"], custody["media_rev"], custody["policy_digest"], custody["extractor_spec"], custody["stt_spec"]) != (
                [*seen.generation], census.media_rev, store.policy_digest, extractor_spec(), stt_spec()) or (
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
            if (why := found["status"] if found["status"] in ("stale_source", "unreadable") else model) != "ready":
                self._postpone(source, why)  # neither the file nor the model can be read now: no fault of what is in it
                return
            self.media_waits.pop(source, None)
        self.media_tries[source, page] += 1  # until it turns out to be done
        if isinstance(page, Speech):
            self._merge_speech(seen, result, custody, source, page, found if answered else {})
            return
        if not answered:
            print(f"atlas: reading media gave no result: {result.status} {result.error}", file=sys.stderr)
            return
        if found["status"] != "ok":
            return
        if source.modality == "pdf" and page is None:
            self.page_sigs[source] = found["page_sigs"]
            return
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
        census, store, spec = seen.media_census, _own_copy(seen.media_obs), custody["stt_spec"]
        state = store.transcript_state(source)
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
        store.advance_transcript(census, source, spec, **onward)
        if self._publish_media(seen, census, store):
            del self.media_tries[source, task]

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
        self.fresh = {**{s: (e[0], e[3], list(zip((d.decode() for d in old.pin.p_sha[units[s]].tolist()), e[4])), e[6], e[7])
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
        """Before the last things are saved: the threads are gone, and so is what they made."""
        if self.search is not None:
            self.search[0].shutdown()
        while self._is_warming():  # loading a model cannot be interrupted
            self._serve(0.05)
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
