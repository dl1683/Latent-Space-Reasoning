"""Working state: claims cite exact live bytes and retire when their evidence or watched scope changes."""
import copy
import hashlib
import io
import json
import sys
import zipfile

import fitz
import pytest

from atlas import working_state as ws
from atlas.extract import extract_docx, extract_pdf

W_NS = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
LIMITS = b"MAX_RETRIES = 3\nTIMEOUT = 30\n# TIMEOUT = 30 is the default\n"
LIM, PDF, DOC, LOGIN = "config/limits.py", "policy/retention.pdf", "legal/contract.docx", "auth/login.md"
REGION = {"source_id": "region/base.md", "exact_quote": "Oslo"}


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
    for source_id, data in {
            LIM: LIMITS, PDF: pdf("Records are kept for 7 years.", "Backups are kept for 90 days."),
            DOC: docx("Preamble.", "The notice period is 60 days."), "region/base.md": b"Primary region is Oslo.\n",
            LOGIN: b"Sessions last 12 hours.\r\nTokens rotate daily.\r\n", "notes/scratch.md": b"Nothing cited here.\n"}.items():
        write(root, source_id, data)
    return root


def commit(state, root, claim_id="c1", *evidence, **kw):
    kw = {"topic": f"topic of {claim_id}", "assertion": f"SENTINEL_{claim_id}", **kw}
    evidence = list(evidence) or [{"source_id": LIM, "line_start": 1, "line_end": 1}]
    return ws.commit_claim(state, root, claim_id=claim_id, evidence_specs=evidence, **kw)


def watch(*terms):
    return {"kind": "term_watch", "terms": list(terms)}


def codes(tombstones):
    return {t["claim_id"]: [r["code"] for r in t["invalidation_reasons"]] for t in tombstones}


def rejects(reason, fn, *args, **kw):
    with pytest.raises(ws.WorkingStateError) as err:
        fn(*args, **kw)
    assert err.value.reason == reason


def test_evidence_resolves_to_exact_live_bytes(corpus):
    state, login = ws.create_working_state(corpus), (corpus / LOGIN).read_bytes()
    dep = commit(state, corpus, "crlf", {"source_id": LOGIN, "exact_quote": "12 hours.\nTokens"})["evidence_deps"][0]
    assert login[dep["byte_start"]:dep["byte_end"]] == b"12 hours.\r\nTokens"
    assert (dep["span_sha256"], dep["line_start"], dep["line_end"]) == (
        hashlib.sha256(b"12 hours.\r\nTokens").hexdigest(), 1, 2)
    for source_id, locator, quote, reader in ((PDF, "pdf:page=1", "90 days", extract_pdf),
                                              (DOC, "docx:para=1", "60 days", extract_docx)):
        dep = commit(state, corpus, quote[:2], {"source_id": source_id, "locator": locator, "exact_quote": quote})["evidence_deps"][0]
        text = {s.locator: s.utf8_bytes for s in reader((corpus / source_id).read_bytes()).segments}[locator]
        assert text[dep["utf8_start"]:dep["utf8_end"]].decode() == quote


def test_bad_commits_are_rejected_without_side_effects(corpus):
    write(corpus, ".env", b"MODE=dev\n")
    state = ws.create_working_state(corpus)
    before = copy.deepcopy(state)
    for reason, evidence, kw in (
            ("quote_not_found", {"source_id": LIM, "exact_quote": "MAX_RETRIES = 4"}, {}),
            ("quote_ambiguous", {"source_id": LIM, "exact_quote": "TIMEOUT"}, {}),
            ("invalid_line_range", {"source_id": LIM, "line_start": 1, "line_end": 4}, {}),
            ("invalid_locator", {"source_id": PDF, "locator": "pdf:page=2", "exact_quote": "90 days"}, {}),
            ("invalid_source_id", {"source_id": "../outside.md", "line_start": 1, "line_end": 1}, {}),
            ("secret_source", {"source_id": ".env", "line_start": 1, "line_end": 1}, {}),
            ("invalid_guard", REGION, {"scope_guards": [watch()]}),
            ("assertion_leak", REGION, {"topic": "Limit is 3", "assertion": "limit  IS 3"})):
        rejects(reason, commit, state, corpus, "c1", evidence, **kw)
    assert state == before
    commit(state, corpus)
    rejects("claim_id_reused", commit, state, corpus)
    write(corpus, LIM, LIMITS + b"\n")
    rejects("stale_manifest", commit, state, corpus, "c2")


def test_credentials_are_rejected_and_ordinary_text_is_not(corpus):
    state = ws.create_working_state(corpus)
    for text in ("sk_live_abcdef1234567890", "ghp_abcdefghijklmnopqrstuvwxyz0123456789", "AKIAIOSFODNN7EXAMPLE",
                 "Authorization: Bearer abcdef0123456789", "postgres://admin:s3cret@db.internal:5432/x",
                 "-----BEGIN RSA PRIVATE KEY-----\nMIIE", "password: hunter2", "password: swordfish",
                 '{"password": "correct horse"}', "DB_PASSWORD=hunter2", "4111 1111 1111 1111", "4111 1111\r\n1111 1111"):
        for field in ({"assertion": text}, {"topic": text}, {"scope_guards": [watch(text)]}):
            rejects("secret_text", commit, state, corpus, **field)
    assert state.claims == []
    for i, text in enumerate((
            "def __init__(self, password: str | bytes)", "password=user_pw", "password=os.environ['DB_PW1']",
            "password: at least 12 characters", "password=${DB_PW1}", "sk_test_utils", "HTTPBearer", "https://host:8080/a@b",
            "0001561550-25-000021", "2025-02-20T10:11:12.123456789Z", "Revenue was 4,111,111,111,111,111",
            hashlib.sha256(b"x").hexdigest())):
        commit(state, corpus, f"ok{i}", assertion=text)
        commit(state, corpus, f"term{i}", scope_guards=[watch(text)])


def test_full_change_cycle(corpus, tmp_path):
    state, path = ws.create_working_state(corpus), tmp_path / ws.STATE_FILENAME
    commit(state, corpus, "raw-hit")
    commit(state, corpus, "raw-sibling", {"source_id": LIM, "line_start": 3, "line_end": 3})
    commit(state, corpus, "pdf-hit", {"source_id": PDF, "locator": "pdf:page=1", "exact_quote": "90 days"})
    commit(state, corpus, "docx", {"source_id": DOC, "locator": "docx:para=1", "exact_quote": "60 days"})
    commit(state, corpus, "dir", {"source_id": LOGIN, "line_start": 1, "line_end": 1}, closed_world=True)
    commit(state, corpus, "term", REGION, scope_guards=[watch("data residency")])
    commit(state, corpus, "control", REGION, closed_world=True, scope_guards=[watch("quantum entanglement")])
    retired_ids = set()

    def step(expected):
        """Maintain, then require exact recall, no stale text anywhere, and an identical reload."""
        nonlocal state
        retired = ws.maintain_working_state(state, corpus)
        assert codes(retired) == expected
        retired_ids.update(expected)
        ws.save_working_state(state, path)
        published = path.read_text("utf-8") + ws.render_working_state_briefing(state)
        assert not [c for c in retired_ids if f"SENTINEL_{c}" in published]
        assert all(c["verified_epoch"] == state.epoch_id for c in state.claims)
        assert ws.load_working_state(path) == state
        state = ws.load_working_state(path)
        return [t["invalidation_reasons"] for t in retired]

    # S1: edit cited content. S2: withdraw a source.
    write(corpus, LIM, LIMITS.replace(b"= 3\n", b"= 5\n", 1))
    write(corpus, PDF, pdf("Records are kept for 7 years.", "Backups are kept for 30 days."))
    step({"raw-hit": ["span_modified"], "raw-sibling": ["sibling_file_edit"], "pdf-hit": ["span_modified"]})
    (corpus / DOC).unlink()
    step({"docx": ["source_withdrawn"]})
    # S3: add a file beside closed-world evidence, then a watched term elsewhere, split across lines in a PDF.
    write(corpus, "auth/override.md", b"Contractor access differs.\n")
    assert step({"dir": ["scope_addition"]}) == [
        [{"code": "scope_addition", "pattern": "auth/**", "affected_sources": ["auth/override.md"]}]]
    write(corpus, "memos/override.pdf", pdf("Cover page.", "Exception: DATA\nresidency moves to Bergen."))
    assert step({"term": ["term_watch_addition"]}) == [
        [{"code": "term_watch_addition", "term": "data residency", "affected_sources": ["memos/override.pdf"]}]]
    # Unrelated edits retire nothing, and restoring old bytes revives nothing.
    write(corpus, "notes/scratch.md", b"Still nothing cited here.\n")
    write(corpus, LIM, LIMITS)
    step({})
    assert [c["claim_id"] for c in state.claims] == ["control"]


@pytest.mark.parametrize("target", ["memos/new.bin", "notes/scratch.md"], ids=["added", "modified"])
def test_unreadable_files_fail_closed_for_term_watches(corpus, target):
    for data in (b"plain text then \x00", "embargo".encode("utf-16"), "\u7981\u8fd0".encode("utf-16-le"),
                 b"\x89PNG\r\n\x1a\n text", b"PK\x03\x04 text", b"plain text \xe2\x82", "D\u00e9lai".encode("latin-1")):
        state = ws.create_working_state(corpus)
        commit(state, corpus, "watch", scope_guards=[watch("embargo")])
        commit(state, corpus, "unwatched")
        original = (corpus / target).read_bytes() if (corpus / target).exists() else None
        write(corpus, target, data)
        assert [t["invalidation_reasons"] for t in ws.maintain_working_state(state, corpus)] == [
            [{"code": "term_watch_unverifiable", "affected_sources": [target]}]]
        (corpus / target).unlink() if original is None else write(corpus, target, original)


def test_reads_and_cache_stay_under_their_caps(tmp_path, monkeypatch):
    for name in "abc":
        write(tmp_path, name, b"x\nCap: 5.\n")  # 10 bytes
    manifest = ws.create_working_state(tmp_path).corpus_manifest
    region, text = 10, sys.getsizeof("x cap: 5.")

    def cached(delta):
        """What the cache holds, oldest first, after checking its byte count against the values themselves."""
        assert delta.cached_bytes == sum(delta._sizes.values()) <= ws.MAX_DELTA_CACHE_BYTES
        assert delta.cached_bytes == (sum(len(r[None]) for r in delta._regions.values())
                                      + sum(map(sys.getsizeof, delta._texts.values())))
        assert set(delta._sizes) == {(kind, s) for kind in ("_regions", "_texts") for s in getattr(delta, kind)}
        return [kind[1] + s for kind, s in delta._sizes]

    # Room for two texts and two regions. Regions and texts push each other out, least recently used first.
    monkeypatch.setattr(ws, "MAX_DELTA_CACHE_BYTES", 2 * (region + text))
    delta = ws._Delta(tmp_path, {}, manifest)
    assert delta.text("a") == delta.text("b") == "x cap: 5."
    assert cached(delta) == ["ra", "ta", "rb", "tb"] and delta.cached_bytes == ws.MAX_DELTA_CACHE_BYTES
    delta.regions("a")  # used again, so `ta` is now the oldest
    delta.regions("c")
    assert cached(delta) == ["rb", "tb", "ra", "rc"]
    delta.text("a")  # made from the region `ra`, which counts as using it; dropping `rb` frees just enough
    assert cached(delta) == ["tb", "rc", "ra", "ta"] and delta.cached_bytes == ws.MAX_DELTA_CACHE_BYTES

    # A value larger than the whole budget is returned, not kept, and pushes nothing out.
    monkeypatch.setattr(ws, "MAX_DELTA_CACHE_BYTES", text - 1)
    delta = ws._Delta(tmp_path, {}, manifest)
    assert delta.text("a") == "x cap: 5." and cached(delta) == ["ra"]

    # A file that grows after its size was checked is read to one byte past the cap, then refused.
    monkeypatch.setattr(ws, "MAX_RAW_READ_BYTES", 64)
    sizes = []

    class Grown(io.BytesIO):
        def read(self, size=-1):
            sizes.append(size)
            return super().read(size)

    monkeypatch.setattr(ws, "open", lambda *_: Grown(b"y" * 1000), raising=False)
    rejects("source_oversized", ws._load_regions, tmp_path, "a", manifest["a"])
    assert sizes == [65]
    # A size already known to be over the cap, from the manifest or the disk, is refused without reading.
    rejects("source_oversized", ws._load_regions, tmp_path, "a", {**manifest["a"], "byte_len": 65})
    write(tmp_path, "b", b"y" * 65)
    rejects("source_oversized", ws._load_regions, tmp_path, "b", manifest["b"])
    assert sizes == [65]


def pin_pdf_extractor(monkeypatch, policy_version):
    spec = {**ws.pdf_extractor_spec(), "policy_version": policy_version}
    monkeypatch.setattr(ws, "pdf_extractor_spec", lambda: spec)


def test_extractor_spec_change_retires_dependents_of_unchanged_files(corpus, monkeypatch):
    write(corpus, "policy/notes.md", b"Retention notes.\n")
    citing, notes = ws.create_working_state(corpus), {"source_id": "policy/notes.md", "exact_quote": "Retention"}
    commit(citing, corpus, "cites", {"source_id": PDF, "locator": "pdf:page=1", "exact_quote": "90 days"})
    commit(citing, corpus, "open", notes)
    with monkeypatch.context() as earlier:  # this manifest was written by an earlier extractor
        pin_pdf_extractor(earlier, 0)
        state = ws.create_working_state(corpus)
    commit(state, corpus, "closed", notes, closed_world=True)
    commit(state, corpus, "term", notes, scope_guards=[watch("90 days")])
    commit(state, corpus, "open", notes)
    before = state.corpus_manifest[PDF]
    assert codes(ws.maintain_working_state(state, corpus)) == {
        "closed": ["scope_content_modified"], "term": ["term_watch_modification"]}
    after = state.corpus_manifest[PDF]
    assert before["file_sha256"] == after["file_sha256"]
    assert before["extractor_spec_sha256"] != after["extractor_spec_sha256"]
    pin_pdf_extractor(monkeypatch, 999)
    assert codes(ws.maintain_working_state(citing, corpus)) == {"cites": ["extractor_spec_changed"]}


def held(claim_id, **kw):
    return {"claim_id": claim_id, "guard_kind": "table_guard", "trigger_source_id": "notes/scratch.md",
            "trigger_bbox": [0, 0, 1, 1], "score": 0.4, "threshold": 0.3, "action": "QUARANTINE_EXIT_TO_RAW", **kw}


def test_quarantine_persists_until_a_raw_recheck(corpus, tmp_path):
    state, path = ws.create_working_state(corpus), tmp_path / "state.json"
    commit(state, corpus, "a", REGION)
    commit(state, corpus, "b", {"source_id": LOGIN, "line_start": 1, "line_end": 1})
    commit(state, corpus, "c")
    ws.save_working_state(state, path)
    path.write_bytes(path.read_bytes().replace(b'"quarantines":[],', b""))  # written before quarantines were stored
    assert ws.load_working_state(path) == state

    before = copy.deepcopy(state)
    for reason, bad in (("unknown_claim", held("nobody")), ("duplicate_quarantine", held("a")),
                        ("invalid_state", held("b", score=float("nan"))), ("invalid_state", held("b", trigger_bbox=[0, 0, 1])),
                        ("invalid_state", held("b", quarantined_at_epoch=1)),
                        ("assertion_leak", held("b", guard_kind="sentinel_C")),
                        ("secret_text", held("b", guard_kind="password:\nhunter2xyz"))):
        rejects(reason, ws.quarantine_claims, state, [held("a"), bad])
        assert state == before  # all or nothing
    record_a, record_b = ws.quarantine_claims(state, [held("a"), held("b")])
    rejects("already_quarantined", ws.quarantine_claims, state, [held("a")])

    # An unrelated edit, a save and a reload keep both withheld; the briefing names them without their assertions.
    write(corpus, "notes/scratch.md", b"Edited.\n")
    assert ws.maintain_working_state(state, corpus) == []
    ws.save_working_state(state, path)
    state = ws.load_working_state(path)
    assert state.quarantines == [record_a, record_b]
    assert [c["status"] for c in state.claims] == ["QUARANTINED", "QUARANTINED", "VALID"]
    briefing = ws.render_working_state_briefing(state)
    assert "- [a] topic of a (quarantined at epoch 0" in briefing
    assert "SENTINEL_c" in briefing and "SENTINEL_a" not in briefing and "SENTINEL_b" not in briefing

    # Only a declared raw re-check, over evidence that still matches, lifts it.
    rejects("raw_verification_required", ws.recertify_quarantined_claim, state, corpus, "a")
    rejects("not_quarantined", ws.recertify_quarantined_claim, state, corpus, "c", raw_verified=True)
    forged = copy.deepcopy(state)
    forged.claims[0]["evidence_deps"][0]["span_sha256"] = "0" * 64
    rejects("evidence_mismatch", ws.recertify_quarantined_claim, forged, corpus, "a", raw_verified=True)
    assert ws.recertify_quarantined_claim(state, corpus, "a", raw_verified=True)["status"] == "VALID"
    assert state.quarantines == [record_b]

    # Editing the evidence of a withheld claim retires the claim and its record.
    write(corpus, LOGIN, b"Sessions last 1 hour.\n")
    rejects("stale_manifest", ws.recertify_quarantined_claim, state, corpus, "b", raw_verified=True)
    assert codes(ws.maintain_working_state(state, corpus)) == {"b": ["span_modified"]}
    assert state.quarantines == [] and [c["claim_id"] for c in state.claims] == ["a", "c"]


def test_patterns_never_carry_the_assertion_or_a_credential(tmp_path):
    for name in ("plans/Acme buys Zenith/memo.md", "plans/other/memo.md", "odd [v1]/memo.md"):
        write(tmp_path, name, b"Signed.\n")
    state = ws.create_working_state(tmp_path)

    def deal(source, assertion="Acme buys Zenith", **kw):
        return commit(state, tmp_path, "deal", {"source_id": source, "exact_quote": "Signed"}, assertion=assertion, **kw)

    def refused(reason, *args, **kw):
        rejects(reason, deal, *args, **kw)
        assert state.claims == []

    glob = lambda pattern: {"scope_guards": [{"kind": "path_glob", "pattern": pattern}]}
    other = "plans/other/memo.md"
    refused("assertion_leak", other, **glob("plans/acme buys zenith/*"))
    refused("assertion_leak", other, **glob("plans/[A]cme buys [Z]enith/*"))
    refused("assertion_leak", "plans/Acme buys Zenith/memo.md", closed_world=True)
    refused("assertion_leak", "odd [v1]/memo.md", assertion="odd [v1]", closed_world=True)
    refused("secret_source", other, **glob("notes/password: hunter2/*"))
    refused("secret_text", other, **glob("notes/pass[w]ord: hunter2/*"))
    refused("secret_source", other, **glob("conf/[.]env"))
    guards = deal(other, closed_world=True, **glob("plans/oth[e]r/*"))["scope_guards"]
    assert [g["pattern"] for g in guards] == ["plans/oth[e]r/*"]  # checked, never rewritten


def test_a_stored_pattern_is_checked_again_when_state_is_loaded(corpus, tmp_path):
    state, path = ws.create_working_state(corpus), tmp_path / "state.json"
    for name in ("live", "gone"):
        commit(state, corpus, name, REGION, assertion=f"FIVE {name}", scope_guards=[{"kind": "path_glob", "pattern": "region/*"}])
    ws.save_working_state(state, path)
    saved = json.loads(path.read_bytes())
    empty = ws._path_guard("none/*", "membership", {})
    for reason, pattern in (("assertion_leak", "five live/*"), ("secret_text", "pass[w]ord: hunter2/*")):
        saved["claims"][0]["scope_guards"][0] = {**empty, "pattern": pattern}
        path.write_text(json.dumps(saved), "utf-8", newline="\n")
        rejects(reason, ws.load_working_state, path)
    write(corpus, "region/new.md", b"new\n")
    ws.maintain_working_state(state, corpus)
    state.tombstones[0]["invalidation_reasons"][0]["pattern"] = "pass[w]ord: hunter2/*"
    rejects("secret_text", ws.save_working_state, state, path)


def test_loader_rejects_tampered_or_malformed_state(corpus, tmp_path):
    state, path = ws.create_working_state(corpus), tmp_path / "state.json"
    commit(state, corpus)
    ws.save_working_state(state, path)
    raw = path.read_bytes()
    for reason, old, new in (("duplicate_key", b'"epoch_id":0', b'"epoch_id":0,"epoch_id":0'),
                             ("invalid_state", b'"epoch_id":0', b'"epoch_id":true'),
                             ("fingerprint_mismatch", b'"notes/scratch.md"', b'"notes/scratcH.md"'),
                             ("invalid_encoding", b"\n", b"\r\n"), ("invalid_json", b"SENTINEL_c1", b"\xff")):
        assert old in raw
        path.write_bytes(raw.replace(old, new, 1))
        rejects(reason, ws.load_working_state, path)
