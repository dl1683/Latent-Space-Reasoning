"""The background process that keeps one folder's index current, and the commands that start, show and stop it.

A daemon holds an operating-system lock on `<index>/daemon.lock` for its whole life and publishes its loopback address
and a fresh token in an owner-only `daemon.json`. Connection threads read only `self.bundle`, a frozen view of one
generation. One writer thread scans and indexes. It commits, brings the index up to date with the folder, reopens it
memory-mapped, writes its traces and history, and only then swaps in the next bundle, under the lock that trace writes
also take. PyMuPDF only ever runs on the thread of `self.pdf`.
"""
from __future__ import annotations

import collections, contextlib, copy, gc, hashlib, itertools, json, os, socket, socketserver, subprocess, sys, threading, time
import traceback, uuid
from pathlib import Path
from typing import Any, Iterator, Mapping, NamedTuple

import atlas  # its submodules load on first use, so `atlas status` and `atlas stop` never import NumPy
from .mcp_living import (LOCK_HELD_EXIT, MAX_TEXT_BYTES, LivingSession, Place, connect_daemon,
                         ensure_daemon, modality_of, parse_place, read_descriptor)
from .mcp_orient import AtlasBackend, LoopbackServer, _NoEncoder, read_hello, serve_frames
from .traces import ChangeJournal, Generation, TraceStore

DRAIN_S, QUIET_EVERY_S, MIN_SIGNAL, UTC = 10.0, 3600.0, 1e-3, "%Y-%m-%dT%H:%M:%SZ"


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
        self.ready, self.stopping, self.wake = (threading.Event() for _ in range(3))
        self.pdf: Any = None  # the one PyMuPDF thread, while `run` is running
        self.bundle: Bundle | None = None
        self.steps: list[tuple] = []  # the published generation, then every one since: (generation, census, active units)
        self.mapped, self.built = True, False  # does the index serve from its files; was it first built by this process
        self.atlas = self.encoder = self.manifest_stat = self.last_quiet = None
        self.policy, self.read_only, self.notices, self.sidecars, self.protected = True, False, [], {}, {}
        self.state, self.detail, self.last_sync, self.last_tick = "starting", "", "", 0.0
        self.stats: dict[str, tuple[int, int]] = {}  # source_id -> (mtime_ns, size) when last read
        self.retry: set[str] = set()  # sources to read again whatever their stat says

    def current_bundle(self, wait_s: float) -> Bundle | None:
        """The generation to answer from. None while an index that was just opened, or that another process just
        replaced, has still to be checked against the folder."""
        ready = self.ready.wait(wait_s)
        if time.monotonic() - self.last_tick > self.poll_s:  # an agent is active again: check now, not in a minute
            self.wake.set()
        return self.bundle if ready else None

    def watch_state(self) -> dict[str, Any]:
        return {"state": self.state, "last_sync_utc": self.last_sync, **({"detail": self.detail} if self.detail else {})}

    def status(self) -> dict[str, Any]:
        b = self.bundle
        shown = {"gen_cursor": b.cursor, "files": sum(b.modalities.values()), "coverage_gaps": b.coverage} if b else {}
        return {"pid": os.getpid(), "watch_state": self.watch_state(), "sidecars": self.sidecars, **shown}

    def suspect(self, source_id: str) -> None:  # a tool saw this source differ from the index: read it again now
        self.retry.add(source_id)
        self.wake.set()

    def stop(self) -> None:
        for event in (self.stopping, self.ready, self.wake):
            event.set()

    def record_trace(self, cursor: str, kind: str, refs: list, event_id: str, summary: str) -> dict[str, Any]:
        with self.fence:
            traces = copy.deepcopy(self.bundle.traces)  # readers keep the old store until this one is on disk
            receipt = traces.record(kind, refs, event_id=event_id, gen_cursor=cursor, summary=summary)
            traces.save(self.index)
            self.bundle = self.bundle._replace(traces=traces)
            return receipt

    def derived_span(self, raw: bytes, p: Any) -> tuple[bytes, int, tuple]:
        """Runs on `self.pdf`. A container pointer's verified span, its offset in the extracted text, and that text's secrets."""
        span = atlas.extract.verify_derived_span(raw, **{name: getattr(p, name) for name in (
            "file_sha256", "extractor_spec_sha256", "locator", "utf8_start", "utf8_end", "derived_span_sha256")})
        if (key := (p.file_sha256, p.extractor_spec_sha256)) not in self.protected:
            read = atlas.extract.extract_pdf if p.locator.startswith("pdf:") else atlas.extract.extract_docx
            segments = read(raw).segments
            text, offsets = atlas.chunk.derived_logical_document(segments)
            entry = {s.locator: o for s, o in zip(segments, offsets)}, atlas.chunk.redact_source_bytes_v3(text)[1]
            self.protected = {**dict(list(self.protected.items())[-31:]), key: entry}
        return span, self.protected[key][0][p.locator] + p.utf8_start, self.protected[key][1]

    def _open_index(self) -> None:
        from . import __main__ as cli
        saved, manifest = self.index / "living.v1.json", self.index / "manifest.json"
        chosen = json.loads(saved.read_bytes()) if saved.exists() else {}  # what a later automatic start must repeat
        chosen.update({k: v for k in ("containers", "encoder", "onnx_model") if (v := self.options[k]) is not None})
        if chosen.get("onnx_model"):
            chosen.setdefault("encoder", "onnx")
        atlas.snapshot.write_sidecar_atomic(saved, json.dumps(chosen).encode())
        model = Path(chosen["onnx_model"]) if chosen.get("encoder") == "onnx" else None
        meta = json.loads(manifest.read_bytes()) if manifest.exists() else None
        self.policy, _ = cli.resolve_container_policy(chosen.get("containers"), meta, fresh_default=True)
        if meta is None:
            self.encoder = cli._onnx_encoder(model, 384, None) if model else atlas.HashingEncoder(dim=256)
            return
        kind = str(meta.get("encoder_id")).split(":")[0]
        self.read_only = kind != "hash-v1" and not (kind == "onnx" and model)
        if self.read_only:  # never load PyTorch, or change an index's encoder, behind the user's back
            self.notices = [f"This older index needs its {kind!r} encoder, which is not loaded: it is served read-only by word"
                            " search. To keep it current, use a new --index folder" + " or --onnx-model" * (kind == "onnx")]
        elif model and kind != "onnx":
            self.notices = ["Built without the ONNX model, so it is not used. To search by meaning, use a new --index."]
        encoder = _NoEncoder() if self.read_only else cli._infer_encoder_from_manifest(
            self.index, None, device="cpu", meta=meta, onnx_model=model if kind == "onnx" else None)
        self.atlas = atlas.Atlas.load(self.index, encoder, mmap=True, load_dense=not self.read_only)
        self.encoder = encoder

    def _note(self) -> None:
        """Remember the current generation as a step of its own, so that two commits never become one history entry."""
        pin = self.atlas.head().payload
        step = Generation.of(pin), pin.source_obs, pin.active_set
        self.steps = [*(s for s in self.steps if s[0] != step[0]), step]

    def _committed(self) -> None:
        self.mapped = False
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
                yield sid, raw  # the engine extracts it before it asks for the next one
            del raw

    def _sync(self, stats: dict[str, tuple[int, int]], failed: list[str], only: set[str], tried: set[str]) -> None:
        census = {} if self.atlas is None else self.atlas.snapshot.source_census
        scan = self._scan(stats, only, census)
        # A file that moved while it was read keeps its indexed version. It is retried at once, then at every check.
        # So does an indexed file that only looked binary or too large meanwhile; one left out by policy was never read.
        refused = [s for s in scan.excluded if s in census and (self.policy or atlas.chunk.container_kind(s) is None)]
        unread = {s for s in (*dict(scan.sources), *scan.empty, *refused) if self._stat(s) != stats[s]}
        unread |= {s for s, _ in scan.errors}
        payloads = self._payloads(scan, stats, unread)  # adds the containers it could not read whole
        if self.atlas is None:  # the stored graph and sub-spans serve no route used here
            built = atlas.Atlas(atlas.AtlasSnapshot.build_from_sources(
                payloads, self.encoder, empty_sources=[s for s in scan.empty if s not in unread],
                include_containers=self.policy, max_degree=0, max_subspans=1), self.encoder)
            built.save(self.index, expected_manifest_token=atlas.engine._ABSENT_MANIFEST_TOKEN)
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
        switch = ["PDF and Word files are switched off here. To add them: `atlas stop`, then `atlas start --containers`."]
        more = {"unextractable_documents": sum(e["container_status"] not in ("ok", "empty_container") for e in derived),
                "unreadable_files": len(self.retry), "notices": self.notices + switch * bool(off),
                "media_not_indexed": dict(collections.Counter(m for s in stats if (m := modality_of(s)) in ("image", "audio", "video")))}
        return {**{name: sum(e.get(name) or 0 for e in derived) for name in ("uncovered_pages", "ocr_candidates")},
                "legacy_containers_disabled": off, **{k: v for k, v in more.items() if v}}

    def _publish(self, stats: Mapping[str, Any]) -> None:
        """Make the engine's committed generation visible, after the traces and history of every step to it are on disk."""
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
        with self.fence:
            if old is None:  # a file that is damaged or belongs to another generation loads empty
                traces = TraceStore.load(self.index, first, policy_digest=digest)
                journal = ChangeJournal.load(self.index, first)
                self.sidecars = {"traces": traces.load_status, "journal": journal.load_status}
                if journal.load_status != "ok" and not self.built:
                    journal.record_gap(first)
            else:
                traces, journal = copy.deepcopy((self.bundle.traces, self.bundle.journal))
            for (_, before, _), (step, after, active) in itertools.pairwise(self.steps):
                report = traces.on_corpus_delta(step, after, policy_digest=digest, active_unit_ids=active)
                journal.record_transition(step, before, after, report)
            traces.save(self.index)
            journal.save(self.index)
            net = journal.query_since()["summary"] or {"added": (), "modified": ()}
            changed = frozenset([*net["added"], *(m["source_id"] for m in net["modified"])])
            self.bundle = Bundle(pin, generation.cursor, traces, journal, coverage, modalities, changed, backend, bridges)
        del self.steps[:-1], old
        gc.collect()

    def _tick(self, full: bool) -> bool:
        """One check of the folder. True when a file had changed."""
        if not (self.index / "daemon.json").exists():
            self.stop()  # the index folder was removed: nothing left to serve
            return False
        if self.encoder is None:
            self._open_index()
        failed: list[str] = []  # folders that could not be listed and files that could not be examined
        stats: dict[str, tuple[int, int]] = {}
        policy = atlas.chunk._ScanPolicy(self.root, ignore_dirs=atlas.chunk.DEFAULT_EXCLUDE_DIRS, exclude_paths=(self.index,))
        note = lambda exc, path: failed.append(os.path.relpath(path, self.root).replace(os.sep, "/"))
        for sid, _ in atlas.chunk._walk_policy_files(policy, self.root, note):
            if (seen := self._stat(sid)) is None:
                failed.append(sid)
            else:
                stats[sid] = seen
        unseen = atlas.__main__._error_protected(self.stats.keys() - stats.keys(), failed)
        stats.update({s: self.stats[s] for s in unseen})  # what could not be examined is not a deletion
        if self.atlas is not None and self.manifest_stat != (now := self._stat(self.index / "manifest.json")):
            if self.atlas.refresh(self.index, allow_epoch_jump=True, allow_lineage_reset=True):
                self.ready.clear()  # another process saved the index: nobody is answered until it matches the folder
            self._note()
            self.manifest_stat, full = now, True
        diff = {s for s, st in stats.items() if self.stats.get(s) != st} | self.stats.keys() - stats.keys()
        tried, self.retry = self.retry, set(failed)  # a failed sync is followed by a full one: nothing is forgotten
        if not self.read_only and (full or diff or tried):
            self.state = "syncing" if self.bundle else "indexing"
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
        """Idle upkeep: old signals fade, negligible ones go, memory is returned. The stores' caps keep it fast."""
        self.last_quiet = time.monotonic()
        with self.fence:
            traces = copy.deepcopy(self.bundle.traces)
            traces.advance(1)
            for table in (traces.units, traces.coaccess_edges, traces.churn):
                for key in [k for k in table if max(traces._now(table, k)) < MIN_SIGNAL]:
                    del table[key]
            traces._drop_unreferenced()
            traces.save(self.index)
            self.bundle = self.bundle._replace(traces=traces)
        gc.collect()

    def _work(self) -> None:
        ticks, wait = 0, 0.0
        while not self.stopping.is_set():
            changed = False
            try:
                changed = self._tick(full=ticks % self.reconcile_every == 0)
                if not changed and (self.last_quiet is None or time.monotonic() - self.last_quiet > QUIET_EVERY_S):
                    self._quiet()
            except (Exception, SystemExit) as exc:  # keep serving the last good generation and try again
                traceback.print_exc()
                self.state, self.manifest_stat = "failed" if self.bundle is None else "blocked", None
                self.detail = f"{exc}"[:200] if isinstance(exc, (OSError, RuntimeError)) else type(exc).__name__
                if self.bundle is not None:
                    self.ready.set()
            ticks, self.last_tick = ticks + 1, time.monotonic()
            wait = self.poll_s if changed or not wait else min(2 * wait, 12 * self.poll_s)  # 5 s -> 10 -> 20 -> 40 -> 60
            self.wake.wait(wait)
            self.wake.clear()

    def _hang_up(self) -> None:
        for conn in list(self.clients):
            with contextlib.suppress(OSError):
                conn.shutdown(socket.SHUT_RDWR)

    def run(self) -> int:
        self.index.mkdir(parents=True, exist_ok=True)
        lock = os.open(self.index / "daemon.lock", os.O_RDWR | os.O_CREAT, 0o600)
        if not atlas.snapshot._try_os_lock(lock):
            print(f"atlas: another process already serves {self.root}", file=sys.stderr)
            return LOCK_HELD_EXIT
        self.pdf = atlas.extract.pdf_worker = atlas.extract.PdfWorker()
        server, threads = LoopbackServer(0, _Handler), []
        server.owner = self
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
            # In this order. If a step raises, the lock stays held until the process ends, and its threads with it.
            self.stop()
            self.gate.close()  # no new request
            if len(threads) == 2:
                server.shutdown()  # no new connection
            while not self.gate.drained(DRAIN_S):  # every request under way is answered
                self._hang_up()  # its client may have stopped reading
            for thread in threads:
                thread.join()  # the writer has finished or given up its commit
            self.pdf.close()
            atlas.extract.pdf_worker = None
            self._hang_up()
            server.server_close()
            if (read_descriptor(self.index) or {}).get("instance_id") == self.instance_id:
                atlas.snapshot._replace_with_retry(self.index / "daemon.json", old := self.index / "daemon.json.old")
                old.unlink()  # renamed first: Windows cannot delete a file while a client has it open
            os.close(lock)  # releases the lock; deleting the file would let two daemons lock different files
        return 0


def cmd_daemon(argv: list[str]) -> int:
    place, args = parse_place("daemon", argv, options=True)
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
    return Daemon(place, vars(args)).run()


def _show(place: Place, status: Mapping[str, Any]) -> int:
    watch, gaps, files = status["watch_state"], status.get("coverage_gaps", {}), status.get("files", 0)
    print(f"{place.root}: {watch['state']} ({files} files, process {status['pid']}) {watch.get('detail', '')}")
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
