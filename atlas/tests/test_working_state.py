"""Mechanical admission tests for `atlas.working_state`: hermetic, CPU only, real PDF and DOCX files."""
import ast
import copy
import hashlib
import io
import json
import subprocess
import sys
import time
import zipfile
from pathlib import Path

import fitz
import pytest

from atlas import working_state as ws
from atlas.extract import extract_docx, extract_pdf

REPO = Path(ws.__file__).resolve().parents[1]
W_NS = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
LIMITS = b"MAX_RETRIES = 3\nTIMEOUT = 30\n# TIMEOUT = 30 is the default\n"


def pdf(*pages):
    doc = fitz.open()
    for text in pages:
        doc.new_page().insert_text((72, 72), text)
    data = doc.tobytes()
    doc.close()
    return data


def docx(*paragraphs):
    body = "".join(f"<w:p><w:r><w:t>{p}</w:t></w:r></w:p>" for p in paragraphs)
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("word/document.xml", f'<w:document xmlns:w="{W_NS}"><w:body>{body}</w:body></w:document>')
    return buf.getvalue()


def write(root, source_id, data):
    path = root / source_id
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)


@pytest.fixture
def corpus(tmp_path):
    root = tmp_path / "corpus"
    write(root, "config/limits.py", LIMITS)
    write(root, "policy/retention.pdf", pdf("Records are kept for 7 years.", "Backups are kept for 90 days."))
    write(root, "legal/contract.docx", docx("Preamble.", "The notice period is 60 days."))
    write(root, "auth/login.md", b"Sessions last 12 hours.\r\nTokens rotate daily.\r\n")
    write(root, "region/base.md", b"Primary region is Oslo.\n")
    write(root, "notes/scratch.md", b"Nothing cited here.\n")
    return root


def commit(state, root, claim_id="c1", evidence=None, **kw):
    kw = {"topic": f"topic of {claim_id}", "assertion": f"SENTINEL_{claim_id}", **kw}
    evidence = evidence or [{"source_id": "config/limits.py", "line_start": 1, "line_end": 1}]
    return ws.commit_claim(state, root, claim_id=claim_id, evidence_specs=evidence, **kw)


def codes(tombstones):
    return {t["claim_id"]: [r["code"] for r in t["invalidation_reasons"]] for t in tombstones}


def rejects(reason, fn, *args, **kw):
    with pytest.raises(ws.WorkingStateError) as err:
        fn(*args, **kw)
    assert err.value.reason == reason


# --- scan and span resolution ---

def test_scan_lists_hashes_and_excludes(corpus):
    for skipped in (".git/config", "a/__pycache__/x.py", ".atlas/s.json", "a/x.pyc", ".env", "a/.env.local",
                    "keys/id_rsa", "keys/ghp_abcdefghijklmnopqrstuvwxyz0123456789.txt", "legal/~$contract.docx",
                    ".x.tmp", ws.STATE_FILENAME, "gold_standard/answers.md"):
        write(corpus, skipped, b"skip me")
    write(corpus, "a/.env.example", b"KEEP=1\n")
    manifest = ws.scan_corpus(corpus)
    assert list(manifest) == ["a/.env.example", "auth/login.md", "config/limits.py", "legal/contract.docx",
                              "notes/scratch.md", "policy/retention.pdf", "region/base.md"]
    assert manifest["config/limits.py"] == {
        "kind": "raw", "file_sha256": hashlib.sha256(LIMITS).hexdigest(), "byte_len": len(LIMITS)}
    raw = (corpus / "policy/retention.pdf").read_bytes()
    assert manifest["policy/retention.pdf"]["extractor_spec_sha256"] == extract_pdf(raw).extractor_spec_sha256
    assert "auth/login.md" not in ws.scan_corpus(corpus, exclude_dirs=("auth",))


def test_spans_resolve_to_exact_live_bytes(corpus):
    state = ws.create_working_state(corpus)
    login = (corpus / "auth/login.md").read_bytes()
    raw_specs = [
        ({"source_id": "auth/login.md", "line_start": 1, "line_end": 1}, b"Sessions last 12 hours.", (1, 1)),
        ({"source_id": "auth/login.md", "line_start": 1, "line_end": 2}, login[:-2], (1, 2)),
        ({"source_id": "auth/login.md", "exact_quote": "rotate daily"}, b"rotate daily", (2, 2)),
        ({"source_id": "auth/login.md", "line_start": 2, "line_end": 2, "exact_quote": "Tokens"}, b"Tokens", (2, 2)),
    ]
    for dep, (_, expected, lines) in zip(
            commit(state, corpus, "raw", [s for s, _, _ in raw_specs])["evidence_deps"], raw_specs, strict=True):
        assert login[dep["byte_start"]:dep["byte_end"]] == expected
        assert dep["span_sha256"] == hashlib.sha256(expected).hexdigest()
        assert (dep["line_start"], dep["line_end"]) == lines

    # Ambiguous in the whole file, unique once bounded by lines.
    quote = {"source_id": "config/limits.py", "exact_quote": "TIMEOUT = 30"}
    rejects("quote_ambiguous", commit, state, corpus, "q", [quote])
    dep = commit(state, corpus, "q", [{**quote, "line_start": 2, "line_end": 2}])["evidence_deps"][0]
    assert dep["byte_start"] == LIMITS.index(b"TIMEOUT")

    for source_id, locator, expected, extractor in (
            ("policy/retention.pdf", "pdf:page=1", "90 days", extract_pdf),
            ("legal/contract.docx", "docx:para=1", "60 days", extract_docx)):
        spec = {"source_id": source_id, "locator": locator, "exact_quote": expected}
        dep = commit(state, corpus, Path(source_id).stem, [spec])["evidence_deps"][0]
        region = {s.locator: s.utf8_bytes for s in extractor((corpus / source_id).read_bytes()).segments}[locator]
        assert region[dep["utf8_start"]:dep["utf8_end"]].decode() == expected
        assert dep["derived_span_sha256"] == hashlib.sha256(expected.encode()).hexdigest()


def test_quotes_match_across_line_endings_with_exact_custody(corpus):
    text = b"Intro.\r\nAlpha one.\r\nBeta two.\r\nGamma.\r\nBeta two.\r\nGamma.\r\nEnd.\r\n"
    write(corpus, "docs/crlf.md", text)
    write(corpus, "docs/mixed.md", b"One.\nTwo.\r\nThree.\nOne.\r\nTwo.\n")
    write(corpus, "memos/lines.pdf",
          pdf("Head line.\nFees are 2 percent.\nTerms are fixed.\nTail line.", "Other page."))
    state = ws.create_working_state(corpus)
    crlf = {"source_id": "docs/crlf.md"}
    for i, (spec, expected, lines) in enumerate([
        ({"exact_quote": "Alpha one.\nBeta two."}, b"Alpha one.\r\nBeta two.", (2, 3)),
        ({"exact_quote": "Alpha one.\r\nBeta two."}, b"Alpha one.\r\nBeta two.", (2, 3)),
        ({"exact_quote": "\nAlpha one.\n"}, b"\r\nAlpha one.\r\n", (1, 2)),  # terminators at the edges stay whole
        ({"exact_quote": "Beta two.\nGamma.", "line_start": 5, "line_end": 6}, b"Beta two.\r\nGamma.", (5, 6)),
    ]):
        dep = commit(state, corpus, f"crlf-{i}", [{**crlf, **spec}])["evidence_deps"][0]
        assert text[dep["byte_start"]:dep["byte_end"]] == expected
        assert dep["span_sha256"] == hashlib.sha256(expected).hexdigest()
        assert (dep["line_start"], dep["line_end"]) == lines
    assert dep["byte_start"] == text.rindex(b"Beta two.")
    rejects("quote_ambiguous", commit, state, corpus, "x", [{**crlf, "exact_quote": "Beta two.\nGamma."}])
    # One LF copy and one CRLF copy are still two matches, whichever ending the quote uses.
    for quote in ("One.\nTwo.", "One.\r\nTwo."):
        rejects("quote_ambiguous", commit, state, corpus, "x", [{"source_id": "docs/mixed.md", "exact_quote": quote}])
    rejects("quote_not_found", commit, state, corpus, "x", [{**crlf, "exact_quote": "Alpha one.\n\nBeta two."}])

    page = {"source_id": "memos/lines.pdf", "locator": "pdf:page=0"}
    dep = commit(state, corpus, "pdf", [{**page, "exact_quote": "2 percent.\r\nTerms are"}])["evidence_deps"][0]
    region = extract_pdf((corpus / "memos/lines.pdf").read_bytes()).segments[0].utf8_bytes
    expected = b"2 percent.\nTerms are"
    assert (dep["utf8_start"], dep["utf8_end"]) == (region.index(expected), region.index(expected) + len(expected))
    assert dep["derived_span_sha256"] == hashlib.sha256(expected).hexdigest()

    # Maintenance re-reads the same offsets: edits elsewhere in the file leave every span intact.
    write(corpus, "docs/crlf.md", text + b"More.\r\n")
    write(corpus, "memos/lines.pdf",
          pdf("Head line.\nFees are 2 percent.\nTerms are fixed.\nTail line.", "Changed page."))
    assert codes(ws.maintain_working_state(state, corpus)) == dict.fromkeys(
        ["crlf-0", "crlf-1", "crlf-2", "crlf-3", "pdf"], ["sibling_file_edit"])


# --- fail-closed commits ---

LIM, PDF, DOC = "config/limits.py", "policy/retention.pdf", "legal/contract.docx"


@pytest.mark.parametrize("reason,change", [
    ("quote_not_found", {"evidence": [{"source_id": LIM, "exact_quote": "MAX_RETRIES = 4"}]}),
    ("quote_not_found", {"evidence": [{"source_id": LIM, "line_start": 1, "line_end": 1, "exact_quote": "TIMEOUT"}]}),
    ("quote_ambiguous", {"evidence": [{"source_id": LIM, "exact_quote": "TIMEOUT"}]}),
    ("invalid_line_range", {"evidence": [{"source_id": LIM, "line_start": 1, "line_end": 4}]}),
    ("invalid_line_range", {"evidence": [{"source_id": LIM, "line_start": 0, "line_end": 1}]}),
    ("invalid_line_range", {"evidence": [{"source_id": LIM, "line_start": 2, "line_end": 1}]}),
    ("invalid_evidence", {"evidence": [{"source_id": LIM, "line_start": 1}]}),
    ("invalid_evidence", {"evidence": [{"source_id": LIM, "byte_start": 0, "byte_end": 5}]}),
    ("invalid_evidence", {"evidence": [{"source_id": PDF, "exact_quote": "90 days"}]}),
    ("invalid_locator", {"evidence": [{"source_id": PDF, "locator": "pdf:page=2", "exact_quote": "90 days"}]}),
    ("invalid_locator", {"evidence": [{"source_id": PDF, "locator": "docx:para=1", "exact_quote": "90 days"}]}),
    ("invalid_locator", {"evidence": [{"source_id": DOC, "locator": "docx:para=01", "exact_quote": "60 days"}]}),
    ("quote_not_found", {"evidence": [{"source_id": PDF, "locator": "pdf:page=0", "exact_quote": "90 days"}]}),
    ("invalid_source_id", {"evidence": [{"source_id": "../outside.md", "line_start": 1, "line_end": 1}]}),
    ("invalid_source_id", {"evidence": [{"source_id": "C:/outside.md", "line_start": 1, "line_end": 1}]}),
    ("invalid_source_id", {"evidence": [{"source_id": "/etc/hosts", "line_start": 1, "line_end": 1}]}),
    ("invalid_source_id", {"evidence": [{"source_id": "config\\limits.py", "line_start": 1, "line_end": 1}]}),
    ("secret_source", {"evidence": [{"source_id": ".env", "line_start": 1, "line_end": 1}]}),
    ("secret_source", {"evidence": [{"source_id": "a/sk_live_abc.txt", "line_start": 1, "line_end": 1}]}),
    ("unknown_source", {"evidence": [{"source_id": "config/new.py", "line_start": 1, "line_end": 1}]}),
    ("secret_text", {"assertion": "password: hunter2"}),
    ("secret_text", {"topic": "token sk_live_abcdef1234567890abcd"}),
    ("empty_text", {"assertion": "  "}),
    ("empty_text", {"topic": ""}),
    ("assertion_leak", {"topic": "Retry limit is 3", "assertion": "retry  LIMIT is 3"}),
    ("invalid_guard", {"scope_guards": [{"kind": "term_watch", "terms": []}]}),
    ("empty_text", {"scope_guards": [{"kind": "term_watch", "terms": [" "]}]}),
    ("invalid_source_id", {"scope_guards": [{"kind": "path_glob", "pattern": "../*"}]}),
    ("invalid_guard", {"scope_guards": [{"kind": "path_glob", "pattern": "*", "watch_mode": "other"}]}),
])
def test_commit_rejections_leave_state_untouched(corpus, reason, change):
    write(corpus, ".env", b"MODE=dev\n")
    state = ws.create_working_state(corpus)
    write(corpus, "config/new.py", b"MAX_RETRIES = 9\n")  # on disk, not yet in the manifest
    before = copy.deepcopy(state)
    rejects(reason, commit, state, corpus, **change)
    assert state == before


def test_stale_manifest_must_be_maintained_before_commit(corpus):
    state = ws.create_working_state(corpus)
    write(corpus, LIM, LIMITS.replace(b"= 3\n", b"= 4\n", 1))
    rejects("stale_manifest", commit, state, corpus)
    ws.maintain_working_state(state, corpus)
    assert commit(state, corpus)["certified_epoch"] == 1


def test_claim_ids_are_never_reused(corpus):
    state = ws.create_working_state(corpus)
    commit(state, corpus)
    rejects("claim_id_reused", commit, state, corpus)
    write(corpus, LIM, LIMITS + b"\n")
    ws.maintain_working_state(state, corpus)
    write(corpus, LIM, LIMITS)  # restoring the original bytes does not resurrect the claim
    assert ws.maintain_working_state(state, corpus) == []
    assert (state.claims, len(state.tombstones)) == ([], 1)
    rejects("claim_id_reused", commit, state, corpus)


# --- the full change cycle ---

RAW_OVERRIDE = "Exception: DATA\nresidency moves to Bergen."


@pytest.mark.parametrize("override,data", [
    ("memos/override.md", RAW_OVERRIDE.encode()),
    ("memos/override.pdf", pdf("Cover page.", RAW_OVERRIDE)),
    ("memos/override.docx", docx("Cover note.", RAW_OVERRIDE)),
], ids=["raw", "pdf", "docx"])
def test_full_change_cycle(corpus, tmp_path, override, data):
    state, path = ws.create_working_state(corpus), tmp_path / "store" / ws.STATE_FILENAME
    commit(state, corpus, "raw-hit")
    commit(state, corpus, "raw-sibling", [{"source_id": LIM, "line_start": 3, "line_end": 3}])
    commit(state, corpus, "pdf-hit", [{"source_id": PDF, "locator": "pdf:page=1", "exact_quote": "90 days"}])
    commit(state, corpus, "pdf-sibling", [{"source_id": PDF, "locator": "pdf:page=0", "exact_quote": "7 years"}])
    commit(state, corpus, "docx", [{"source_id": DOC, "locator": "docx:para=1", "exact_quote": "60 days"}])
    commit(state, corpus, "dir", [{"source_id": "auth/login.md", "line_start": 1, "line_end": 1}], closed_world=True)
    region = [{"source_id": "region/base.md", "exact_quote": "Oslo"}]
    commit(state, corpus, "term", region, scope_guards=[{"kind": "term_watch", "terms": ["data residency"]}])
    commit(state, corpus, "control", region, closed_world=True,
           scope_guards=[{"kind": "term_watch", "terms": ["quantum entanglement"]}])
    alive, retired_ids = {c["claim_id"] for c in state.claims}, set()

    def step(expected, **delta):
        """Maintain, then check exact recall, exact preservation, no stale text, and a clean reload."""
        nonlocal state, alive
        epoch = state.epoch_id + 1
        retired = ws.maintain_working_state(state, corpus)
        assert codes(retired) == expected
        assert state.last_delta == {"from_epoch": epoch - 1, "to_epoch": epoch,
                                    "added": [], "modified": [], "removed": [], **delta}
        alive -= set(expected)
        retired_ids.update(expected)
        assert {c["claim_id"]: c["verified_epoch"] for c in state.claims} == dict.fromkeys(alive, epoch)
        ws.save_working_state(state, path)
        briefing, saved = ws.render_working_state_briefing(state), path.read_text("utf-8")
        for claim_id in retired_ids:
            assert f"SENTINEL_{claim_id}" not in briefing
            assert f"SENTINEL_{claim_id}" not in saved
            assert f"[{claim_id}] topic of {claim_id} (retired" in briefing
        for claim_id in alive:
            assert f"SENTINEL_{claim_id}" in briefing.split("## INVALIDATED")[0]
        assert ws.load_working_state(path) == state
        state = ws.load_working_state(path)
        return retired

    # S1: edit one raw line and one PDF page.
    write(corpus, LIM, LIMITS.replace(b"MAX_RETRIES = 3", b"MAX_RETRIES = 5"))
    write(corpus, PDF, pdf("Records are kept for 7 years.", "Backups are kept for 30 days."))
    step({"raw-hit": ["span_modified"], "raw-sibling": ["sibling_file_edit"],
          "pdf-hit": ["span_modified"], "pdf-sibling": ["sibling_file_edit"]}, modified=[LIM, PDF])
    # S2: withdraw a source.
    (corpus / DOC).unlink()
    assert step({"docx": ["source_withdrawn"]}, removed=[DOC])[0]["prior_evidence_sources"] == [DOC]
    # S3a: add a file next to closed-world evidence.
    write(corpus, "auth/override.md", b"Contractor access differs.\n")
    retired = step({"dir": ["scope_addition"]}, added=["auth/override.md"])
    assert retired[0]["invalidation_reasons"] == [
        {"code": "scope_addition", "pattern": "auth/*", "affected_sources": ["auth/override.md"]}]
    # S3b: add a watched term elsewhere, split across a line break and in another case.
    write(corpus, override, data)
    retired = step({"term": ["term_watch_addition"]}, added=[override])
    assert retired[0]["invalidation_reasons"] == [
        {"code": "term_watch_addition", "term": "data residency", "affected_sources": [override]}]
    # S4: edit an unrelated file, then change nothing.
    write(corpus, "notes/scratch.md", b"Still nothing cited here.\n")
    step({}, modified=["notes/scratch.md"])
    assert alive == {"control"}
    before = copy.deepcopy(state)
    assert ws.maintain_working_state(state, corpus) == []
    assert state == before


@pytest.mark.parametrize("target,cited,data", [
    ("notes/scratch.md", {"exact_quote": "Nothing cited"}, RAW_OVERRIDE.encode()),
    (PDF, {"locator": "pdf:page=1", "exact_quote": "90 days"}, pdf("Records are kept for 7 years.", RAW_OVERRIDE)),
    (DOC, {"locator": "docx:para=1", "exact_quote": "60 days"}, docx("Preamble.", RAW_OVERRIDE)),
], ids=["raw", "pdf", "docx"])
def test_term_edited_into_an_uncited_file(corpus, target, cited, data, monkeypatch):
    state, reads = ws.create_working_state(corpus), []
    region = [{"source_id": "region/base.md", "exact_quote": "Oslo"}]
    watch = [{"kind": "term_watch", "terms": ["data residency"]}]
    commit(state, corpus, "term", region, scope_guards=watch)
    commit(state, corpus, "other-term", region, scope_guards=[{"kind": "term_watch", "terms": ["embargo"]}])
    commit(state, corpus, "unwatched", region)
    commit(state, corpus, "cites-it", [{"source_id": target, **cited}], scope_guards=watch)
    write(corpus, target, data)
    real = ws._load_regions
    monkeypatch.setattr(ws, "_load_regions", lambda root, s, entry: reads.append(s) or real(root, s, entry))
    retired = {t["claim_id"]: t["invalidation_reasons"] for t in ws.maintain_working_state(state, corpus)}
    assert retired.pop("term") == [
        {"code": "term_watch_modification", "term": "data residency", "affected_sources": [target]}]
    assert retired.pop("cites-it") == [{"code": "span_modified", "source_id": target}]
    assert retired == {} and reads == [target]  # one read shared by evidence checks and every watcher


@pytest.mark.parametrize("term,data", [
    ("SSI", b"Safe Superintelligence (SSI)"),
    ("SSI", b"SSI's terms"),
    ("cross-origin", b"Allow Cross-Origin, but only once."),
    ("early-stage equity", b"Holds Early-Stage\nEquity."),
])
def test_terms_match_whole_tokens_only(corpus, term, data):
    state = ws.create_working_state(corpus)
    region = [{"source_id": "region/base.md", "exact_quote": "Oslo"}]
    commit(state, corpus, "term", region, scope_guards=[{"kind": "term_watch", "terms": [term]}])
    inside = b"accessible assist mission professionals across-origin early-stage equityholder"
    write(corpus, "memos/inside.md", inside)
    write(corpus, "notes/scratch.md", inside)
    assert ws.maintain_working_state(state, corpus) == []
    write(corpus, "memos/whole.md", data)
    write(corpus, "notes/scratch.md", data)
    retired = ws.maintain_working_state(state, corpus)
    assert [(t["claim_id"], t["invalidation_reasons"]) for t in retired] == [("term", [
        {"code": "term_watch_addition", "term": term, "affected_sources": ["memos/whole.md"]},
        {"code": "term_watch_modification", "term": term, "affected_sources": ["notes/scratch.md"]}])]


def test_oversized_raw_files_are_unverifiable_and_never_read(corpus, monkeypatch):
    assert ws.MAX_RAW_READ_BYTES == 32 * 1024 * 1024
    monkeypatch.setattr(ws, "MAX_RAW_READ_BYTES", 64)
    state = ws.create_working_state(corpus)
    watch = [{"kind": "term_watch", "terms": ["embargo"]}]
    commit(state, corpus, "watch", scope_guards=watch)
    commit(state, corpus, "unwatched")
    write(corpus, "memos/at-cap.md", b"x" * 64)
    assert ws.maintain_working_state(state, corpus) == []
    write(corpus, "memos/over-cap.md", b"x" * 65)
    write(corpus, "notes/scratch.md", b"y" * 65)

    def unexpected(*args):
        raise AssertionError(f"read {args[1]}")

    monkeypatch.setattr(ws, "_load_regions", unexpected)
    retired = ws.maintain_working_state(state, corpus)
    assert [(t["claim_id"], t["invalidation_reasons"]) for t in retired] == [("watch", [
        {"code": "term_watch_unverifiable", "affected_sources": ["memos/over-cap.md", "notes/scratch.md"]}])]


def test_path_glob_modes_and_scope(corpus):
    write(corpus, "app/[id]/page.md", b"Route.\n")
    write(corpus, "root.md", b"Root file.\n")
    state = ws.create_working_state(corpus)
    glob = lambda pattern, mode="membership": [{"kind": "path_glob", "pattern": pattern, "watch_mode": mode}]
    route = commit(state, corpus, "bracket-dir", [{"source_id": "app/[id]/page.md", "exact_quote": "Route"}],
                   closed_world=True)
    top = commit(state, corpus, "root-dir", [{"source_id": "root.md", "exact_quote": "Root"}], closed_world=True)
    commit(state, corpus, "members", scope_guards=glob("region/**"))
    commit(state, corpus, "contents", scope_guards=glob("region/**", "content"))
    explicit = commit(state, corpus, "explicit", scope_guards=glob("legal/*"), closed_world=True)
    assert [g["member_count"] for g in (*route["scope_guards"], *top["scope_guards"])] == [1, 1]
    assert [g["pattern"] for g in explicit["scope_guards"]] == ["legal/*"]

    write(corpus, "region/base.md", b"Primary region is Bergen.\n")
    assert codes(ws.maintain_working_state(state, corpus)) == {"contents": ["scope_content_modified"]}
    write(corpus, "region/eu/north.md", b"Nested.\n")
    assert codes(ws.maintain_working_state(state, corpus)) == {"members": ["scope_addition"]}
    (corpus / DOC).unlink()
    assert codes(ws.maintain_working_state(state, corpus)) == {"explicit": ["scope_removal"]}
    write(corpus, "app/[id]/extra.md", b"More.\n")
    assert codes(ws.maintain_working_state(state, corpus)) == {"bracket-dir": ["scope_addition"]}
    write(corpus, "root2.md", b"More.\n")
    assert codes(ws.maintain_working_state(state, corpus)) == {"root-dir": ["scope_addition"]}


def test_containers_are_extracted_only_when_changed_and_unreadable_ones_fail_closed(corpus, monkeypatch):
    state, calls = ws.create_working_state(corpus), []
    real_spec = ws.pdf_extractor_spec()
    monkeypatch.setattr(ws, "extract_pdf", lambda raw: calls.append(1) or extract_pdf(raw))
    watch = [{"kind": "term_watch", "terms": ["embargo"]}]
    commit(state, corpus, "pdf", [{"source_id": PDF, "locator": "pdf:page=1", "exact_quote": "90 days"}])
    commit(state, corpus, "watch-1", scope_guards=watch)
    commit(state, corpus, "watch-2", scope_guards=watch)
    calls.clear()
    write(corpus, "notes/scratch.md", b"Edited.\n")
    assert ws.maintain_working_state(state, corpus) == [] and calls == []  # unchanged PDF is not opened
    write(corpus, "memos/plain.pdf", pdf("Lunch menu."))
    assert ws.maintain_working_state(state, corpus) == [] and calls == [1]  # one read shared by two watchers
    write(corpus, "memos/broken.pdf", b"not a pdf")
    write(corpus, PDF, b"not a pdf")
    assert codes(ws.maintain_working_state(state, corpus)) == {
        "pdf": ["span_modified"], "watch-1": ["term_watch_unverifiable"], "watch-2": ["term_watch_unverifiable"]}

    write(corpus, PDF, pdf("Backups are kept for 90 days."))
    ws.maintain_working_state(state, corpus)
    commit(state, corpus, "spec", [{"source_id": PDF, "locator": "pdf:page=0", "exact_quote": "90 days"}])
    commit(state, corpus, "raw")
    monkeypatch.setattr(ws, "pdf_extractor_spec", lambda: {**real_spec, "policy_version": 999})
    epoch = state.epoch_id
    assert codes(ws.maintain_working_state(state, corpus)) == {"spec": ["extractor_spec_changed"]}
    assert (state.epoch_id, [c["claim_id"] for c in state.claims]) == (epoch + 1, ["raw"])


# --- persistence ---

def saved_state(corpus, path):
    """A state holding one live claim (raw + DOCX evidence, both guard kinds) and one tombstone."""
    state = ws.create_working_state(corpus)
    commit(state, corpus, "old", [{"source_id": PDF, "locator": "pdf:page=1", "exact_quote": "90 days"}])
    commit(state, corpus, "live", [{"source_id": LIM, "line_start": 1, "line_end": 1},
                                   {"source_id": DOC, "locator": "docx:para=1", "exact_quote": "60 days"}],
           assertion="Délai: SENTINEL_live", closed_world=True,
           scope_guards=[{"kind": "term_watch", "terms": ["embargo"]}])
    (corpus / PDF).unlink()
    ws.maintain_working_state(state, corpus)
    ws.save_working_state(state, path)
    return state


def test_fresh_process_round_trip(corpus, tmp_path):
    path, again = tmp_path / "state.json", tmp_path / "again.json"
    state = saved_state(corpus, path)
    script = ("import sys; from atlas import working_state as ws; s = ws.load_working_state(sys.argv[1]); "
              "assert ws.maintain_working_state(s, sys.argv[3]) == []; ws.save_working_state(s, sys.argv[2]); "
              "sys.stdout.buffer.write(ws.render_working_state_briefing(s).encode())")
    out = subprocess.run([sys.executable, "-c", script, path, again, corpus], cwd=REPO, capture_output=True)
    assert out.returncode == 0, out.stderr.decode()
    assert again.read_bytes() == path.read_bytes()
    assert out.stdout.decode() == ws.render_working_state_briefing(state)
    assert b"\r" not in path.read_bytes()
    assert sorted(p.name for p in tmp_path.iterdir()) == ["again.json", "corpus", "state.json"]  # no temp files


def test_failed_publish_keeps_the_previous_file(corpus, tmp_path, monkeypatch):
    path = tmp_path / "state.json"
    state, before = saved_state(corpus, path), path.read_bytes()
    commit(state, corpus, "later")

    def fail(*_):
        raise OSError("disk error")

    monkeypatch.setattr(ws.os, "replace", fail)
    with pytest.raises(OSError, match="disk error"):
        ws.save_working_state(state, path)
    assert path.read_bytes() == before
    assert sorted(p.name for p in tmp_path.iterdir()) == ["corpus", "state.json"]


def set_at(*keys, value):
    def apply(doc):
        for key in keys[:-1]:
            doc = doc[key]
        doc[keys[-1]] = value
    return apply


@pytest.mark.parametrize("reason,tamper", [
    ("invalid_state", set_at("schema", value="atlas.working_state.v2")),
    ("invalid_state", set_at("extra", value=1)),
    ("invalid_state", set_at("epoch_id", value=True)),
    ("invalid_state", set_at("state_id", value="not-a-uuid")),
    ("invalid_state", set_at("corpus_manifest", LIM, "file_sha256", value="A" * 64)),
    ("fingerprint_mismatch", set_at("corpus_manifest", LIM, "file_sha256", value="a" * 64)),
    ("invalid_source_id", set_at("corpus_manifest", "../x.md", value={})),
    ("invalid_source_id", set_at("corpus_manifest", "/x.md", value={})),
    ("invalid_source_id", set_at("corpus_manifest", "a\\x.md", value={})),
    ("secret_source", set_at("corpus_manifest", "a/.env", value={})),
    ("secret_source", set_at("tombstones", 0, "prior_evidence_sources", value=["certs/server.pem"])),
    ("invalid_state", set_at("tombstones", 0, "assertion", value="SENTINEL_old")),
    ("invalid_state", set_at("tombstones", 0, "invalidation_reasons", 0, "assertion", value="SENTINEL_old")),
    ("claim_id_reused", set_at("tombstones", 0, "claim_id", value="live")),
    ("invalid_state", set_at("claims", 0, "evidence_deps", 0, "file_sha256", value="a" * 64)),
    ("invalid_state", set_at("claims", 0, "evidence_deps", 1, "locator", value="docx:para=01")),
    ("invalid_state", set_at("claims", 0, "evidence_deps", 0, "byte_end", value=len(LIMITS) + 1)),
    ("invalid_state", set_at("claims", 0, "evidence_deps", 0, "line_start", value=2)),  # past line_end
    ("invalid_state", set_at("claims", 0, "evidence_deps", 0, "line_start", value=0)),
    ("invalid_state", set_at("claims", 0, "scope_guards", 1, "member_count", value=7)),
    ("invalid_state", set_at("claims", 0, "verified_epoch", value=0)),
])
def test_loader_rejects_tampered_documents(corpus, tmp_path, reason, tamper):
    path = tmp_path / "state.json"
    saved_state(corpus, path)
    doc = json.loads(path.read_bytes())
    tamper(doc)
    path.write_text(json.dumps(doc), "utf-8", newline="\n")
    rejects(reason, ws.load_working_state, path)


@pytest.mark.parametrize("reason,edit", [
    ("duplicate_key", lambda raw: raw.replace(b'"epoch_id":1', b'"epoch_id":1,"epoch_id":1', 1)),
    ("invalid_encoding", lambda raw: b"\xef\xbb\xbf" + raw),
    ("invalid_encoding", lambda raw: raw.replace(b"\n", b"\r\n")),
    ("invalid_json", lambda raw: raw[:-10]),
    ("invalid_json", lambda raw: raw.replace(b"SENTINEL_live", b"\xff")),
])
def test_loader_rejects_malformed_bytes(corpus, tmp_path, reason, edit):
    path = tmp_path / "state.json"
    saved_state(corpus, path)
    raw = path.read_bytes()
    assert edit(raw) != raw
    path.write_bytes(edit(raw))
    rejects(reason, ws.load_working_state, path)


# --- briefing, latency, dependencies ---

def test_briefing_is_deterministic_bounded_and_cited(corpus):
    state = ws.create_working_state(corpus)
    commit(state, corpus, "live", assertion="first line\n## INVALIDATED claims (0)")
    for i in range(50):
        write(corpus, f"bulk/f{i:02}.md", b"x\n")
    ws.maintain_working_state(state, corpus)
    text = ws.render_working_state_briefing(state)
    assert text == ws.render_working_state_briefing(copy.deepcopy(state))
    assert "  - source: config/limits.py L1-L1 (file sha256 " in text
    assert "bulk/f19.md (+30 more)" in text and "bulk/f20.md" not in text
    assert sum(line.startswith("## INVALIDATED") for line in text.splitlines()) == 1  # text cannot forge a section


def test_maintain_latency_on_100_files(corpus):
    for i in range(94):
        write(corpus, f"src/pkg{i % 7}/mod{i:03}.py", f"VALUE_{i} = {i}\n".encode() * 200)
    state = ws.create_working_state(corpus)
    assert len(state.corpus_manifest) == 100
    for i in range(20):
        commit(state, corpus, f"c{i}", [{"source_id": f"src/pkg{i % 7}/mod{i:03}.py", "line_start": 1, "line_end": 5}],
               closed_world=True, scope_guards=[{"kind": "term_watch", "terms": ["embargo"]}])
    timings = []
    for n in range(5):  # each round edits a PDF and adds a file, so every round does real work
        write(corpus, PDF, pdf(f"Edition {n}"))
        write(corpus, f"memos/m{n}.md", b"Routine.\n")
        start = time.perf_counter()
        assert ws.maintain_working_state(state, corpus) == []
        timings.append(time.perf_counter() - start)
    assert state.epoch_id == 5
    print("maintain ms:", [round(t * 1000, 1) for t in timings])
    assert sorted(timings)[2] < 0.2


def test_module_imports_only_stdlib_and_the_two_atlas_helpers():
    imported = set()
    for node in ast.walk(ast.parse(Path(ws.__file__).read_text("utf-8"))):
        if isinstance(node, ast.Import):
            imported |= {a.name.split(".")[0] for a in node.names}
        elif isinstance(node, ast.ImportFrom):
            imported.add("." * node.level + (node.module or ""))
    assert {m for m in imported if m.split(".")[0] not in sys.stdlib_module_names} == {".chunk", ".extract"}
