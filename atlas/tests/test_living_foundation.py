"""Foundation of the living index: one scan order and policy, bounded containers, honest coverage and history."""
import hashlib
import io
import json
import os
import zipfile

import fitz
import numpy as np
import pytest

from atlas import __main__ as main_mod, chunk, extract, snapshot as snap_mod, traces, working_state as ws
from atlas.chunk import is_excluded_relpath, iter_scan_sources, scan_directory_sources
from atlas.embed import HashingEncoder
from atlas.engine import Atlas
from atlas.snapshot import AtlasSnapshot, generation_cursor
from atlas.traces import ChangeJournal, Generation, TraceStore, UnitRef

W_NS = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
LONG = "Quarterly retention review covers seven regions and nineteen vendors this year."  # over 60 characters


def sha(data):
    return hashlib.sha256(data if isinstance(data, bytes) else data.encode()).hexdigest()


def put(root, files):
    for rel, data in files.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data if isinstance(data, bytes) else data.encode())


def pdf(*pages):
    """One page per spec: text, plus `image` / `drawing` to place one."""
    doc = fitz.open()
    pix = fitz.Pixmap(fitz.csRGB, fitz.IRect(0, 0, 8, 8))
    for text, *visuals in pages:
        page = doc.new_page()
        if text:
            page.insert_text((72, 72), text)
        if "image" in visuals:
            page.insert_image(fitz.Rect(72, 100, 172, 200), pixmap=pix)
        if "drawing" in visuals:
            page.draw_rect(fitz.Rect(72, 100, 172, 200))
    data = doc.tobytes()
    doc.close()
    return data


def docx(text):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("word/document.xml", f'<w:document xmlns:w="{W_NS}"><w:body><w:p><w:r><w:t>{text}</w:t></w:r></w:p>'
                                         "</w:body></w:document>")
    return buf.getvalue()


# --- one order and one policy for every corpus walk ---

def test_every_scan_lists_sources_in_posix_string_order(tmp_path):
    names = ["a/x.md", "a.md", "a0.md", "B.md", "a/B.md", "a-b/x.md", "Z/y.md"]
    put(tmp_path, dict.fromkeys(names, "text\n") | {"b/empty.md": b"", "a!.md": b"", "a/bin.dat": b"\0\1", "a.dat": b"\0"})
    scan = scan_directory_sources(str(tmp_path))
    assert [s for s, _ in scan.sources] == sorted(names) == ["B.md", "Z/y.md", "a-b/x.md", "a.md", "a/B.md", "a/x.md", "a0.md"]
    assert (scan.empty, scan.excluded) == (["a!.md", "b/empty.md"], ["a.dat", "a/bin.dat"])
    held = dict(scan.sources)
    again = scan_directory_sources(str(tmp_path), skip_unchanged_sha256={s: sha(b) for s, b in held.items()})
    assert again.unchanged == sorted(names) == [s for s in ws.scan_corpus(tmp_path) if s in held]


def test_index_and_working_state_share_exclusions_but_only_the_latter_hashes_binaries(tmp_path):
    put(tmp_path, {
        ".gitignore": "*.log\n/private/\n", "a.md": "a", "sub/keep.md": "k", "x.log": "x", "private/p.md": "p",
        **{f"{d}/gen.md": "g" for d in (".atlas", ".next", "dist", "build", "node_modules", "__pycache__", ".venv")},
        "sub/dist/gen.md": "g", ".env": "K=1", "logo.bin": b"\x89PNG\r\n\x1a\n\0", "~$a.md": "lock"})
    indexed = {s for s, _ in scan_directory_sources(str(tmp_path)).sources}
    watched = ws.scan_corpus(tmp_path)
    assert indexed - {"~$a.md"} == {".gitignore", "a.md", "sub/keep.md"} == set(watched) - {"logo.bin"}
    assert watched["logo.bin"]["file_sha256"] == sha(b"\x89PNG\r\n\x1a\n\0")
    for rel, out in (("a.md", False), ("sub/dist/gen.md", True), ("x.log", True), ("private/p.md", True), (".env", True)):
        assert is_excluded_relpath(tmp_path, rel) is out
    for bad in ("../a.md", "/a.md", "a\\b.md", "C:/a.md", "sub/a.md:stream", "sub/a\n.md", "a\u202e.md", ""):
        with pytest.raises(ValueError):
            is_excluded_relpath(tmp_path, bad)
    # A caller's own directory list replaces the defaults, except for the index itself.
    custom = set(ws.scan_corpus(tmp_path, exclude_dirs=["sub"]))
    assert "dist/gen.md" in custom and not custom & {"sub/keep.md", ".atlas/gen.md", "x.log"}


def test_a_broken_ignore_file_aborts_instead_of_looking_like_a_change(tmp_path):
    put(tmp_path, {"a.md": "a\n"})
    state = ws.create_working_state(tmp_path)
    put(tmp_path, {".gitignore": "[bad\n"})
    with pytest.raises(chunk.IgnorePolicyError):
        ws.maintain_working_state(state, tmp_path)
    assert state.epoch_id == 0 and list(state.corpus_manifest) == ["a.md"]


def test_one_line_with_a_nul_byte_is_skipped_and_any_other_damage_aborts(tmp_path):
    put(tmp_path, dict.fromkeys(("app.py", "debug.log", "out/o.txt", "tmp/t.txt", "foo", ".env"), "x = 1\n"))
    admitted = lambda: {s for s, _ in chunk.iter_admitted_files(tmp_path)} - {".gitignore"}
    rules = "out/\n*.log\n{}tmp/\n!.env\n"  # no rule brings a credential file back
    put(tmp_path, {".gitignore": rules.format("foo\0bar\n")})
    with pytest.warns(UserWarning, match="line 3 has a NUL byte"):
        assert admitted() == {"app.py", "foo"}
    for codec, bom in (("utf-16-le", b"\xff\xfe"), ("utf-16-be", b"\xfe\xff"), ("utf-8", b"\xef\xbb\xbf")):
        put(tmp_path, {".gitignore": bom + rules.format("foo\r\n").encode(codec)})
        assert admitted() == {"app.py"}
        put(tmp_path, {".gitignore": bom + rules.format("foo\0bar\r\n").encode(codec)})
        with pytest.warns(UserWarning, match="line 3 has a NUL byte"):
            assert admitted() == {"app.py", "foo"}
        for bad, why in (("out/\na\0b\n*.log\nc\0\n", "line 2: NUL byte, also on line 4"), ("a\0b\n", "no other rule")):
            put(tmp_path, {".gitignore": bom + bad.encode(codec)})
            with pytest.raises(chunk.IgnorePolicyError, match=why):
                admitted()
    for bad, why in ((b"out/\na\0b\n*.log\nc\0\n", "line 2: NUL byte, also on line 4"), (b"a\0\n[bad\n", "line 2: unterminated"),
                     (b"out/\na\0b\n\xff\n", "utf-8"), (b"\0" * 64, "no other rule"), (b"\xff\xfeo", "utf-16")):
        put(tmp_path, {".gitignore": bad})
        with pytest.raises(chunk.IgnorePolicyError, match=why) as refused:
            admitted()
        assert "fix or remove" in str(refused.value) and "disable" not in str(refused.value)


def test_lines_that_powershell_appended_are_read_and_other_nul_bytes_still_abort(tmp_path):
    put(tmp_path, dict.fromkeys(("app.py", "debug.log", "out/o.txt", "tmp/t.txt", "sentinel.txt", ".env"), "x = 1\n"))
    admitted = lambda: {s for s, _ in scan_directory_sources(str(tmp_path), ignore_secrets=False).sources} - {".gitignore"}
    wide = lambda *lines, end="\r\n": "".join(line + end for line in lines).encode("utf-16-le")
    bom = b"\xff\xfe"
    for appended in (
        wide("*.log", ".env", "sentinel.txt"), wide("*.log", ".env", "sentinel.txt", end="\n"), bom + wide("*.log", ".env") + bom + wide("sentinel.txt"),
        wide("", "*.log", "", ".env") + "sentinel.txt".encode("utf-16-le"), wide("*.log", ".env") + b"sentinel.txt\n",
    ):
        for before in (b"out/\ntmp/\n", b"out/\r\ntmp/\r\n", wide("out/", "tmp/")):
            put(tmp_path, {".gitignore": before + appended})
            assert admitted() == {"app.py"}, (before, appended)
    ours = b"out/\ntmp/\n"
    for bad in (ours[:-1] + wide("*.log", ".env"), ours + wide("caf\u00e9", "\u8acb"), ours + "*.log\n.env\n".encode("utf-16-be"), ours + b"a\0b\n\0c\0\n",
                ours + wide("*.log") + b"a\0b\nc\0d\n", ours + b"\r\0\n\0a\0b\n"):
        put(tmp_path, {".gitignore": bad})
        with pytest.raises(chunk.IgnorePolicyError, match="NUL byte|utf-8"):
            admitted()


def test_ignore_rules_nest_and_a_new_rule_retires_indexed_sources(tmp_path):
    root, idx = tmp_path / "corpus", tmp_path / "index"
    put(root, {".gitignore": "*.log\n", "a.md": "a\n", "x.log": "x\n", "sub/.gitignore": "!keep.log\n", "sub/keep.log": "k\n"})
    assert main_mod.main(["build", str(root), "--out", str(idx), "--encoder", "hash", "--dim", "64"]) == 0
    sources = lambda: AtlasSnapshot.load(idx).active_source_ids()
    assert sources() == {".gitignore", "a.md", "sub/.gitignore", "sub/keep.log"}
    sync, before = ["maintain", str(idx), "--sync", str(root)], (idx / "manifest.json").read_bytes()
    put(root, {"sub/.gitignore": "[bad\n"})
    with pytest.raises(SystemExit, match="ignore rules"):
        main_mod.main(sync)
    assert (idx / "manifest.json").read_bytes() == before
    put(root, {"sub/.gitignore": "# fine\n", ".gitignore": "*.log\na.md\n"})
    assert main_mod.main(sync) == 0 and sources() == {".gitignore", "sub/.gitignore"}


def test_a_changed_binary_or_oversized_file_still_retires_term_watches(tmp_path, monkeypatch):
    put(tmp_path, {"a.md": "Limit is 5.\n", "dist/skip.bin": b"\0"})
    monkeypatch.setattr(ws, "MAX_RAW_READ_BYTES", 64)
    for name, data in (("new.bin", b"text \0"), ("big.md", b"y" * 65)):
        state = ws.create_working_state(tmp_path)
        ws.commit_claim(state, tmp_path, topic="limit", assertion="FIVE", evidence_specs=[
            {"source_id": "a.md", "exact_quote": "5"}], scope_guards=[{"kind": "term_watch", "terms": ["embargo"]}])
        put(tmp_path, {name: data, "dist/skip.bin": data})
        (tomb,) = ws.maintain_working_state(state, tmp_path)
        assert tomb["invalidation_reasons"] == [{"code": "term_watch_unverifiable", "affected_sources": [name]}]


# --- containers: limits, coverage, bounded memory ---

def test_container_limits_are_shared_and_enforced(monkeypatch):
    assert (extract.MAX_CONTAINER_BYTES, extract.MAX_PAGES) == (64 * 1024 * 1024, 1000)
    assert chunk._MAX_CONTAINER_BYTES == ws.MAX_RAW_READ_BYTES == extract.MAX_CONTAINER_BYTES
    spec = extract.pdf_extractor_spec()
    assert (spec["max_container_bytes"], spec["max_pages"]) == (64 * 1024 * 1024, 1000)
    monkeypatch.setattr(extract, "MAX_PAGES", 1)
    with pytest.raises(extract.ContainerExtractionError, match="resource_limit_pdf"):
        extract.extract_pdf(pdf(["one"], ["two"]))


def test_uncovered_pages_and_ocr_candidates_are_independent(monkeypatch):
    raw = pdf([""], ["", "image"], ["", "drawing"], ["Fig. 1", "image"], ["Fig. 2"], [LONG, "image"])
    ext = extract.extract_pdf(raw)
    assert (ext.total_pages, ext.uncovered_pages) == (6, 3)
    assert (ext.ocr_candidates, ext.ocr_candidate_pages) == (3, (1, 2, 3))
    monkeypatch.setattr(extract, "MAX_OCR_PAGE_INDICES", 2)
    ext = extract.extract_pdf(raw)
    assert (ext.ocr_candidates, ext.ocr_candidate_pages) == (3, (1, 2))


def test_an_image_that_no_page_shows_is_not_an_ocr_candidate():
    doc = fitz.open(stream=pdf(["", "image"], ["Fig. 1"]), filetype="pdf")
    shown, bare = doc[0], doc[1]
    doc.xref_set_key(bare.xref, "Resources", doc.xref_get_key(shown.xref, "Resources")[1])  # listed, never drawn
    raw = doc.tobytes()
    assert fitz.open(stream=raw, filetype="pdf")[1].get_images()
    assert extract.extract_pdf(raw).ocr_candidate_pages == (0,)


def test_a_pdf_that_needs_repair_is_still_refused():
    raw = pdf([LONG], [LONG]).replace(b"startxref", b"startxxxx")
    assert fitz.open(stream=raw, filetype="pdf").page_count == 2  # readable once repaired
    with pytest.raises(extract.ContainerExtractionError, match="corrupt_pdf: document required repair"):
        extract.extract_pdf(raw)


def test_coverage_survives_reload_and_older_manifests_default_to_zero(tmp_path):
    put(tmp_path / "c", {"scan.pdf": pdf([LONG], ["", "image"], ["Fig. 1", "drawing"]), "d.docx": docx("Terms apply.")})
    atlas = Atlas.from_directory(tmp_path / "c", encoder=HashingEncoder(dim=64), atlas_dir=tmp_path / "i",
                                 include_containers=True)
    counts = lambda s: {sid: (e["uncovered_pages"], e["ocr_candidates"]) for sid, e in s.source_census.items()}
    loaded = AtlasSnapshot.load(tmp_path / "i")
    assert counts(atlas.snapshot) == counts(loaded) == {"scan.pdf": (1, 2), "d.docx": (None, 0)}
    old = json.loads(json.dumps(loaded.source_census))
    assert old["scan.pdf"].pop("ocr_candidates") == 2
    assert snap_mod._census_from_json(old)["scan.pdf"]["ocr_candidates"] == 0
    for bad in (-1, True, "2", None):
        with pytest.raises(ValueError, match="ocr_candidates"):
            snap_mod._census_from_json({"scan.pdf": {**old["scan.pdf"], "ocr_candidates": bad}})


def test_containers_are_opt_in_and_streaming_changes_nothing(tmp_path):
    root = tmp_path / "c"
    put(root, {"a.md": "Orchard notes.\n", "b.pdf": pdf([LONG]), "c/d.docx": docx("Terms apply."), "e.pdf": pdf(["Tail"]),
               "f.md": "Closing notes.\n"})
    build = lambda **kw: Atlas.from_directory(root, encoder=HashingEncoder(dim=64), **kw).snapshot
    assert not [s for s, e in build().source_census.items() if e.get("kind") == "derived"]
    buffered = AtlasSnapshot.build_from_sources(
        scan_directory_sources(str(root), include_containers=True).sources, HashingEncoder(dim=64), include_containers=True)
    streamed = build(include_containers=True)
    span = lambda p: p.derived_span_sha256 if p.kind == "derived" else p.sha256
    rows = lambda s: [(uid, s.pointers[uid].source_id, span(s.pointers[uid])) for uid in sorted(s.active_ids)]
    whole = lambda s: {sid: (e["content_sha256"], e["byte_len"]) for sid, e in s.source_census.items()}
    assert rows(streamed) == rows(buffered) and whole(streamed) == whole(buffered)
    assert build(include_containers=True, extensions=[".docx"]).active_source_ids() == {"c/d.docx"}


def test_from_directory_honours_exclusions_and_refuses_a_partial_scan(tmp_path, monkeypatch):
    root = tmp_path / "c"
    put(root, {"a.md": "Kept.\n", "drafts/b.md": "Left out.\n", "scans/c.pdf": pdf([LONG])})
    build = lambda *skip: Atlas.from_directory(root, encoder=HashingEncoder(dim=64), include_containers=True, exclude_paths=skip)
    assert build(str(root / "drafts"), str(root / "scans")).snapshot.active_source_ids() == {"a.md"}
    real = chunk._read_scanned_file

    def locked(path, *a, **kw):
        if path.name == "a.md":
            raise PermissionError("locked by another program")
        return real(path, *a, **kw)

    monkeypatch.setattr(chunk, "_read_scanned_file", locked)
    with pytest.raises(OSError, match="directory scan failed: a.md"):
        build()


def test_a_file_that_cannot_be_examined_is_an_error_and_not_a_deletion(tmp_path, monkeypatch):
    put(tmp_path, {"a.md": "Kept.\n", "b.md": "Locked.\n"})
    real = type(tmp_path).stat

    def denied(path, **kw):
        if path.name == "b.md":
            raise PermissionError("in use")
        return real(path, **kw)

    monkeypatch.setattr(type(tmp_path), "stat", denied)
    scan = scan_directory_sources(str(tmp_path))
    assert [s for s, _ in scan.sources] == ["a.md"] and [s for s, _ in scan.errors] == ["b.md"]


def test_a_file_that_changes_during_its_read_is_not_accepted(tmp_path, monkeypatch):
    put(tmp_path, {"a.pdf": pdf([LONG])})
    scan = scan_directory_sources(str(tmp_path), include_containers=True, defer_containers=True)
    verify, looks = chunk._verify_scanned_handle, []

    def touch_after_the_read(*args):
        looks.append(args)
        if len(looks) == 2:
            os.utime(tmp_path / "a.pdf", ns=(1, 1))
        return verify(*args)

    monkeypatch.setattr(chunk, "_verify_scanned_handle", touch_after_the_read)
    with pytest.raises(OSError, match="modified while"):
        list(iter_scan_sources(tmp_path, scan))


def test_a_library_with_nothing_extractable_still_indexes(tmp_path):
    put(tmp_path / "c", {"broken.pdf": b"%PDF-1.7 not really"})
    atlas = Atlas.from_directory(tmp_path / "c", encoder=HashingEncoder(dim=64), atlas_dir=tmp_path / "i", include_containers=True)
    entry = AtlasSnapshot.load(tmp_path / "i").source_census["broken.pdf"]
    assert (entry["container_status"], entry["indexed_unit_count"]) == ("excluded:corrupt_pdf", 0)
    assert atlas.orient("anything", k=2).pointers == ()


def test_a_container_lost_between_scan_and_read_aborts_the_build(tmp_path):
    put(tmp_path, {"a.pdf": pdf([LONG]), "b.pdf": pdf([LONG])})
    scan = scan_directory_sources(str(tmp_path), include_containers=True, defer_containers=True)
    assert (scan.sources, scan.deferred) == ([], ["a.pdf", "b.pdf"])
    (tmp_path / "a.pdf").write_bytes(b"")
    with pytest.raises(OSError, match="changed size"):
        list(iter_scan_sources(tmp_path, scan))
    (tmp_path / "a.pdf").unlink()
    with pytest.raises(OSError):
        list(iter_scan_sources(tmp_path, scan))


# --- traces and history over a real index ---

BODY = "".join(f"Line {i} of the {{0}} ledger is settled.\n" for i in range(1, 9))


class Index:
    """A corpus, its saved index, and both sidecars moved forward together, as a maintainer would."""

    def __init__(self, root):
        self.root, self.dir = root / "corpus", root / "index"
        put(self.root, {f"{n}.md": BODY.format(n) for n in "abc"})
        self.atlas = Atlas.from_directory(self.root, encoder=HashingEncoder(dim=64), atlas_dir=self.dir)
        self.store, self.journal = TraceStore(self.gen), ChangeJournal(self.gen)

    gen = property(lambda self: Generation.of(self.atlas.snapshot))

    def ref(self, sid):
        snap = self.atlas.snapshot
        uid, entry = snap.source_to_units[sid][0], snap.source_census[sid]
        return UnitRef(sid, uid, entry["occurrence_id"], snap.pointers[uid].sha256, entry["content_sha256"])

    def note(self, kind, *sids, event=None, summary=""):
        self.count = getattr(self, "count", 0) + 1
        return self.store.record(kind, [self.ref(s) for s in sids], event_id=event or f"e{self.count}",
                                 gen_cursor=self.gen.cursor, summary=summary, verified_opens=sids)

    def change(self, edits=(), withdraw=()):
        before = self.atlas.snapshot.source_census
        self.atlas.maintain(add_or_edit_sources=[(s, d.encode()) for s, d in dict(edits).items()],
                            withdraw_sources=withdraw, persist_dir=self.dir)
        after = self.atlas.snapshot.source_census
        self.journal.record_transition(self.gen, before, after)
        return self.store.on_corpus_delta(self.gen, after, active_unit_ids=self.atlas.snapshot.active_ids)


@pytest.fixture
def index(tmp_path):
    return Index(tmp_path)


def refused(reason, fn, *args, **kw):
    with pytest.raises(ValueError) as err:
        fn(*args, **kw)
    assert err.value.reason == reason


def test_cursors_and_pointer_ids_name_one_committed_generation(index):
    snap, gen = index.atlas.snapshot, index.gen
    assert generation_cursor(snap) == generation_cursor(index.atlas.head().payload) == gen.cursor
    assert gen.cursor == f"{snap.lineage_id}:{snap.epoch_id}:{snap.data_version}:{snap._loaded_manifest_sha256[:16]}"
    assert traces.parse_gen_cursor(gen.cursor) == (*gen[:3], gen.manifest_sha256[:16])
    old = traces.make_ptr_id(gen.cursor, 3)
    index.change({"a.md": BODY.format("new")})
    assert old.startswith("p_") and old.endswith("_3") and traces.make_ptr_id(index.gen.cursor, 3) != old
    for bad in ("", "x", gen.cursor + ":1", gen.cursor.upper(), None):
        refused("invalid_cursor", traces.parse_gen_cursor, bad)
    index.atlas.maintain(withdraw_sources=["b.md"])  # in memory only: nothing was committed
    refused("invalid_generation", generation_cursor, index.atlas.snapshot)


def test_signals_rise_decay_and_count_each_event_once(index):
    store, key = index.store, index.ref("a.md")[:4]
    assert index.note("access", "a.md", event="same")["status"] == "recorded"
    once = store.channels(key)
    assert once == {"access_fast": pytest.approx(0.2), "access_slow": pytest.approx(0.02), "inhibit_fast": 0.0, "churn": 0.0}
    assert index.note("access", "a.md", event="same")["status"] == "duplicate" and store.channels(key) == once
    store.advance(2)
    assert store.channels(key)["access_fast"] == pytest.approx(0.2 * 0.8 ** 2)
    for _ in range(80):
        index.note("dead_end", "a.md")
    assert store.channels(key)["access_fast"] < 1e-6 < 0.99 < store.channels(key)["inhibit_fast"] <= 1.0
    assert index.store.trace_rerank is False
    index.note("confirmed", "c.md", "a.md")
    assert list(store.coaccess_edges) == ["a.md\0c.md"]


def test_only_the_active_generation_and_exact_identities_are_accepted(index):
    cursor, ref = index.gen.cursor, index.ref("a.md")
    record = lambda *a, **kw: index.store.record(*a, **{"event_id": "x", "gen_cursor": index.gen.cursor, **kw})
    index.note("access", "a.md")
    index.change({"b.md": BODY.format("new")})
    refused("stale_generation", record, "access", [ref], gen_cursor=cursor)
    refused("source_identity_mismatch", record, "access", [ref._replace(file_sha256="0" * 64)])
    refused("invalid_unit", record, "access", [ref._replace(span_digest=ref.span_digest[:16])])  # never truncated
    refused("secret_refused", record, "access", [ref._replace(source_id="keys/sk_live_abcdef1234567890.md")])
    refused("invalid_kind", record, "fact", [ref])
    refused("invalid_unit_count", record, "conflict", [ref, ref], summary="same unit twice")
    assert len(index.store.units) == 1


def test_notes_and_conflicts_are_labelled_and_never_hold_a_secret(index):
    index.note("note", "a.md", summary="  Ledger a\n was  renamed. ")
    index.note("conflict", "a.md", "b.md", summary="The two ledgers disagree.")
    (note,), (conflict,) = index.store.agent_notes, index.store.conflict_trails
    assert (note["label"], note["summary"]) == ("agent_note", "Ledger a was renamed.")
    assert (conflict["channel"], len(conflict["units"])) == ("CANDIDATE", 2)
    secret = "4f9aK2mQ8xZ7vB1nR5tY3wE6uI0pLsDq"
    for text in ("password: hunter2", "password:\nhunter2xyz", "use ghp_abcdefghijklmnopqrstuvwxyz0123456789"):
        refused("secret_text", index.note, "note", "a.md", summary=text)
    index.note("note", "a.md", summary=f"rotate {secret} soon")  # not a known shape: blanked like source text
    index.store.save(index.dir)
    assert secret not in (index.dir / "traces.v1.json").read_text() and "rotate" in index.store.agent_notes[-1]["summary"]
    refused("text_too_long", index.note, "note", "a.md", summary="x" * 301)
    refused("invalid_summary", index.note, "note", "a.md")


def test_every_table_is_bounded_and_evicts_the_weakest_first(index, monkeypatch):
    ref = index.ref("a.md")
    unit = lambda sid, n=0: ref._replace(source_id=sid, unit_id=n)
    hit = lambda kind, *refs: index.store.record(kind, refs, event_id=f"h{index.store.logical_tick}",
                                                 gen_cursor=index.gen.cursor, summary="s", verified_opens=[r[0] for r in refs])
    for name, cap in (("MAX_UNITS", 3), ("MAX_EDGES", 5), ("MAX_DEGREE", 2), ("MAX_NOTES", 2), ("MAX_CONFLICTS", 2)):
        monkeypatch.setattr(traces, name, cap)
    for n in (0, 0, 1, 2, 3):
        hit("access", unit("a.md", n))
    assert sorted(k[1] for k in index.store.units) == [0, 2, 3]  # unit 1 was hit once, longest ago
    hit("confirmed", *(unit(f"s{i}.md") for i in range(6)))
    ends = [s for k in index.store.coaccess_edges for s in k.split("\0")]
    assert len(index.store.coaccess_edges) <= 5 and max(map(ends.count, ends)) <= 2
    for _ in range(3):
        hit("note", unit("a.md"))
        hit("conflict", unit("a.md"), unit("a.md", 1))
    assert (len(index.store.agent_notes), len(index.store.conflict_trails)) == (2, 2)


def test_source_changes_drop_exactly_the_records_that_cited_them(index):
    index.note("confirmed", "a.md", "b.md")
    index.note("confirmed", "b.md", "c.md")
    index.note("note", "a.md", summary="SENTINEL about a")
    index.note("note", "c.md", summary="about c")
    index.note("conflict", "a.md", "c.md", summary="SENTINEL a against c")
    report = index.change({"a.md": BODY.format("edited")})
    assert report == {"reset": None, "affected_notes": ["n1"], "affected_conflicts": ["c3"],
                      "affected_sources": {"n1": ["a.md"], "c3": ["a.md"]}}  # never c.md, which did not change
    store = index.store
    assert {k[0] for k in store.units} == {"b.md", "c.md"} and list(store.coaccess_edges) == ["b.md\0c.md"]
    assert store.channels(index.ref("a.md")[:4]) == {
        "access_fast": 0.0, "access_slow": 0.0, "inhibit_fast": 0.0, "churn": pytest.approx(0.02)}
    index.change(withdraw=["b.md"])
    store.save(index.dir)
    saved = (index.dir / "traces.v1.json").read_text()
    assert "SENTINEL" not in saved and "b.md" not in saved and "about c" in saved


def test_extractor_policy_and_lineage_changes_reset_what_they_invalidate(index):
    gen, census = index.gen, index.atlas.snapshot.source_census
    later = gen._replace(data_version=gen.data_version + 1, manifest_sha256="1" * 64)
    drifted = {**census, "a.md": {**census["a.md"], "extractor_spec_sha256": "2" * 64}}
    for reset, to, table, policy, left in (
            (None, later, census, None, 2), (None, later, drifted, None, 1), ("policy", later, census, "new", 0),
            ("lineage", later._replace(lineage="f" * 32), census, None, 0),
            ("history", gen._replace(epoch_id=0), census, None, 0)):
        store = TraceStore(gen)
        for sid in ("a.md", "b.md"):
            store.record("note", [index.ref(sid)], event_id=sid, gen_cursor=gen.cursor, summary="n")
        report = store.on_corpus_delta(to, table, policy_digest=policy)
        assert (report["reset"], len(report["affected_notes"]), len(store.agent_notes)) == (reset, 2 - left, left)
        assert store.generation == to


def test_sidecars_reload_exactly_or_not_at_all(index, monkeypatch):
    index.note("confirmed", "a.md", "b.md")
    index.note("note", "a.md", summary="café is closed")
    index.change({"c.md": BODY.format("edited")})
    for side, held in ((index.store, "agent_notes"), (index.journal, "transitions")):
        path = index.dir / side.FILENAME
        side.save(index.dir)
        good, load = path.read_bytes(), type(side).load
        same = load(index.dir, index.gen)
        assert same.load_status == "ok" and same._doc() == side._doc() and getattr(same, held)
        for raw in (good[:-9], good.replace(b".md", b".mx", 1), b"[]"):
            path.write_bytes(raw)
            bad = load(index.dir, index.gen)
            assert bad.load_status == "damaged" and not getattr(bad, held)
        path.write_bytes(good)
        same_cursor = index.gen._replace(manifest_sha256=index.gen.manifest_sha256[:16] + "0" * 48)
        other = load(index.dir, same_cursor)
        assert other.load_status == "generation_mismatch" and not getattr(other, held)
        with monkeypatch.context() as small:
            small.setattr(traces, "MAX_SIDECAR_BYTES", len(good) - 1)
            assert load(index.dir, index.gen).load_status == "oversized"
        path.unlink()
        assert load(index.dir, index.gen).load_status == "missing"
    index.store.save(index.dir)
    assert TraceStore.load(index.dir, index.gen, policy_digest="other").load_status == "policy_mismatch"
    assert not list(index.dir.glob("*.tmp"))


def test_a_resealed_sidecar_with_impossible_contents_is_refused(index):
    index.note("confirmed", "a.md", "b.md")
    index.note("note", "a.md", summary="n")
    index.note("conflict", "a.md", "b.md", summary="c")
    index.store.save(index.dir)
    path = index.dir / "traces.v1.json"
    doc = json.loads(path.read_bytes())["payload"]

    def reseal(**changes):
        text = json.dumps({**doc, **changes}, sort_keys=True, separators=(",", ":"))
        path.write_text(f'{{"payload":{text},"sha256":"{sha(text)}"}}\n', "ascii", newline="\n")
        return TraceStore.load(index.dir, index.gen)

    assert reseal().load_status == "ok"
    for changes in ({"conflict_trails": [{**doc["conflict_trails"][0], "channel": "FACT"}]},
                    {"agent_notes": [{**doc["agent_notes"][0], "label": "verified"}]},
                    {"units": [[*doc["units"][0][:4], 2.0, *doc["units"][0][5:]]]}, {"units": [doc["units"][0][:-1]]},
                    {"churn": {"a.md": [-0.5, 1]}}, {"churn": {"a.md": [0.5, 0.5, 1]}}, {"churn": {"a.md": [0.5, 99]}},
                    {"units": [[*doc["units"][0][:-1], -1]]}, {"units": [[]]}, {"logical_tick": -1}, {"logical_tick": 3.0},
                    {"coaccess_edges": {"a.md\0b.md": [1]}}, {"churn": {"ghp_abcdefghijklmnopqrstuvwxyz0123456789": [0.5, 1]}},
                    {"agent_notes": [{**doc["agent_notes"][0], "summary": "password: hunter2"}]},
                    {"conflict_trails": [{**doc["conflict_trails"][0], "summary": "two\nlines"}]}):
        bad = reseal(**changes)
        assert bad.load_status == "damaged" and not (bad.units or bad.agent_notes or bad.conflict_trails), changes


def test_an_oversized_sidecar_sheds_its_weakest_records(index, monkeypatch):
    ref = index.ref("a.md")
    for n in range(60):
        index.store.record("access", [ref._replace(unit_id=n)], event_id=str(n), gen_cursor=index.gen.cursor)
    monkeypatch.setattr(traces, "MAX_SIDECAR_BYTES", 6000)
    index.store.save(index.dir)
    assert (index.dir / "traces.v1.json").stat().st_size <= 6000
    kept = sorted(k[1] for k in TraceStore.load(index.dir, index.gen).units)
    assert kept and kept == list(range(60 - len(kept), 60))
    saved = (index.dir / "traces.v1.json").read_bytes()
    monkeypatch.setattr(traces, "MAX_SIDECAR_BYTES", 50)  # not even an empty store fits
    for side in (index.store, index.journal):
        refused("oversized", side.save, index.dir)
    assert (index.dir / "traces.v1.json").read_bytes() == saved


def test_a_saved_summary_is_stable_under_cleaning(index):
    index.note("note", "a.md", summary="Bearer AKIA api_key " + "deadbeef" * 5 + " = https://a.b/c")
    index.store.save(index.dir)
    assert TraceStore.load(index.dir, index.gen).agent_notes == index.store.agent_notes


def test_active_units_may_come_as_any_iterable_of_ids(index):
    for n, active in enumerate((iter, np.array, list, set)):
        index.note("access", "a.md", "b.md")
        ids = [int(u) for u in index.atlas.snapshot.source_to_units["a.md"]]
        index.store.on_corpus_delta(index.gen, index.atlas.snapshot.source_census, active_unit_ids=active(ids))
        assert {k[0] for k in index.store.units} == {"a.md"}, active


def test_history_keeps_each_step_and_never_fakes_a_cumulative_diff(index):
    start, lines = index.gen.cursor, BODY.format("a").splitlines(True)
    edit = lambda *rows: "".join("Changed.\n" if i in rows else line for i, line in enumerate(lines, 1))
    index.change({"a.md": edit(2), "b.md": BODY.format("b") + "More.\n"})
    middle = index.gen.cursor
    index.change({"a.md": edit(2, 7), "d.md": "New.\n"}, withdraw=["c.md"])
    full = index.journal.query_since(start)
    assert [t["from_cursor"] for t in full["transitions"]] == [start, middle]
    assert [t["to_cursor"] for t in full["transitions"]] == [middle, index.gen.cursor] and full["history_status"] == "ok"
    item = lambda sid, spans: {"source_id": sid, "delta_status": "exact", "changed_line_intervals": spans}
    assert [t["modified"] for t in full["transitions"]] == [
        [item("a.md", [[2, 2]]), item("b.md", [[9, 9]])], [item("a.md", [[7, 7]])]]
    assert full["summary"] == {"added": ["d.md"], "removed": ["c.md"], "modified": [
        {"source_id": "a.md", "delta_status": "unknown", "changed_line_intervals": "unknown"}, item("b.md", [[9, 9]])]}
    assert index.journal.query_since(middle)["summary"]["modified"] == [item("a.md", [[7, 7]])]
    assert index.journal.query_since(start, paths=["b.md"])["summary"] == {
        "added": [], "modified": [item("b.md", [[9, 9]])], "removed": []}
    now = index.journal.query_since(index.gen.cursor)
    assert (now["history_status"], now["transitions"]) == ("ok", [])
    index.change({"d.md": "Newer.\n"}, withdraw=["b.md"])
    index.change({"b.md": "Back.\n"}, withdraw=["d.md"])
    net = index.journal.query_since(middle)["summary"]
    assert net["added"] == [] and net["removed"] == ["c.md"]  # d.md came and went; b.md was replaced
    assert net["modified"][1] == {"source_id": "b.md", "delta_status": "unknown", "changed_line_intervals": "unknown"}


def test_history_accepts_any_spelling_of_a_path(index):
    start = index.gen.cursor
    index.change({"src/deep/e.md": "One.\n", "a.md": BODY.format("new")})
    everything = index.journal.query_since(start)["summary"]
    for spelling in ("src/deep", "src\\deep\\", "./src/deep/e.md", ".\\src", "/src/"):
        assert index.journal.query_since(start, paths=[spelling])["summary"]["added"] == ["src/deep/e.md"], spelling
    for whole in ("", ".", "./"):
        assert index.journal.query_since(start, paths=[whole])["summary"] == everything


def test_unreachable_history_is_reported_not_guessed(index, monkeypatch):
    start = index.gen.cursor
    monkeypatch.setattr(traces, "MAX_TRANSITIONS", 2)
    for n in range(3):
        index.change({"a.md": BODY.format(n)})
    for cursor in (start, "f" * 32 + ":1:1:" + "0" * 16, "nonsense"):
        lost = index.journal.query_since(cursor)
        assert (lost["history_status"], lost["transitions"], lost["summary"]) == ("history_unavailable", [], None)
    assert len(index.journal.query_since()["transitions"]) == 2
    index.journal.record_transition(index.gen._replace(lineage="f" * 32), {}, {})
    assert index.journal.query_since()["history_status"] == "history_unavailable"


def test_commits_that_were_not_seen_are_a_gap_and_never_an_empty_difference(index):
    start, census = index.gen, index.atlas.snapshot.source_census
    later = lambda n: start._replace(data_version=start.data_version + n, manifest_sha256=f"{n:x}" * 64)
    index.journal.record_transition(later(2), census, census)  # a file may have changed and changed back
    for since in ("", start.cursor):
        lost = index.journal.query_since(since)
        assert (lost["history_status"], lost["transitions"], lost["summary"]) == ("history_unavailable", [], None)
    assert index.journal.query_since(later(2).cursor)["history_status"] == "ok"  # nothing has changed since then
    index.journal.record_transition(later(3), census, {s: e for s, e in census.items() if s != "a.md"})
    index.journal.save(index.dir)
    journal = ChangeJournal.load(index.dir, later(3))
    assert journal.load_status == "ok" and journal.query_since(start.cursor)["history_status"] == "history_unavailable"
    known = journal.query_since()
    assert (known["from_cursor"], known["summary"]["removed"]) == (later(2).cursor, ["a.md"])


def test_retired_records_follow_the_path_filter_of_the_change_that_retired_them(index):
    start = index.gen
    index.note("note", "a.md", summary="about a")
    index.note("conflict", "b.md", "c.md", summary="b against c")
    before = index.atlas.snapshot.source_census
    index.atlas.maintain(add_or_edit_sources=[("a.md", b"New.\n"), ("b.md", b"New.\n")], persist_dir=index.dir)
    after = index.atlas.snapshot.source_census
    index.journal.record_transition(index.gen, before, after, index.store.on_corpus_delta(index.gen, after))
    lost = lambda *paths: [[s["affected_notes"], s["affected_conflicts"]]
                           for s in index.journal.query_since(start.cursor, paths)["transitions"]]
    assert lost() == [[["n1"], ["c2"]]] and lost("a.md") == [[["n1"], []]] and lost("b.md") == [[[], ["c2"]]]
    assert lost("c.md") == [[[], []]]  # cited by the conflict, but it is not what changed


def test_history_marks_unmeasured_edits_unknown_and_never_names_secret_paths():
    entry = lambda digest, rev=0, status="initial", spans=(): {
        "content_sha256": digest * 64, "occurrence_id": 1, "revision_count": rev, "delta_status": status,
        "changed_line_intervals": spans}
    before = {"a.md": entry("a", 1, "exact", ((1, 1),)), "b.md": entry("a"), "sk_live_abcdef1234567890.md": entry("a")}
    after = {"a.md": entry("b", 1, "exact", ((1, 1),)),  # digest-only change: the old intervals are not this edit's
             "b.md": entry("b", 2, "exact", ((3, 3),)),  # two revisions: the last one's intervals are not the whole edit
             "ghp_abcdefghijklmnopqrstuvwxyz0123456789.md": entry("a")}
    delta = snap_mod.census_delta(before, after)
    unknown = lambda sid: {"source_id": sid, "delta_status": "unknown", "changed_line_intervals": "unknown"}
    assert delta == {"added": [], "removed": [], "modified": [unknown("a.md"), unknown("b.md")]}
