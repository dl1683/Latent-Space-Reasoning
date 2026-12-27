"""Delivery guard adversarial coverage and real-corpus false-positive receipt."""
from pathlib import Path
import re
import time
from types import SimpleNamespace

import pytest

from atlas import _open_guard as guard, chunk
from atlas.chunk import _random_token_v3, chunk_bytes
from atlas.tests.test_mcp_living_v2a import docx

REPO = Path(__file__).resolve().parents[2]
PYTEST_CORPUS = REPO / "data_local/cross_corpus_eval/repos/pytest"


@pytest.mark.parametrize("source_id", [
    ".env", "config/.env.production", "tls/server.pem", "tls/server.key", ".ssh/id_rsa",
    ".ssh/id_ed25519", "credentials.json", ".netrc", ".npmrc", ".pypirc",
])
def test_secret_paths_refuse_the_whole_nonempty_document(source_id):
    assert guard.is_secret_path(source_id)
    assert guard.scan_secret_char_intervals("ordinary text", source_id=source_id) == ((0, 13),)
    assert guard.scan_secret_char_intervals("", source_id=source_id) == ()


@pytest.mark.parametrize("text", [
    "password=abc1",
    "password=example_REAL_SECRET",
    "client_secret: 'a'",
    "access-token = short",
    "sk-abcdefghijk",
    "sk_live_abcdefghijk",
    "sk_test_abcdefghijk",
    "pk_live_abcdefghijk",
    "rk_live_abcdefghijk",
    "ghp_abcdefghijkl",
    "gho_abcdefghijkl",
    "ghu_abcdefghijkl",
    "ghs_abcdefghijkl",
    "ghr_abcdefghijkl",
    "github_pat_abcdefghijkl",
    "glpat-abcdefghijkl",
    "AKIA1234567890ABCDEF",
    "ASIA1234567890ABCDEF",
    "AIza12345678901234567890",
    "xoxb-123456",
    "Bearer abcdefghijklmnopqrst",
    "eyJabcdefgh.abcdefgh.abcdefgh",
    "-----BEGIN RSA PRIVATE KEY-----\nabc123\n-----END RSA PRIVATE KEY-----",
    "-----BEGIN PRIVATE KEY-----\nabc123",
    "4111111111111111",
    "4111 1111 1111 1111",
    "4111-1111-1111-1111",
    "ab1cd2ef3gh4ij5",
])
def test_every_locked_secret_class_is_detected(text):
    intervals = guard.scan_secret_char_intervals(text)
    assert intervals, text
    assert intervals == tuple(sorted(intervals))
    assert all(0 <= start < end <= len(text) for start, end in intervals)
    redacted = guard.redact_text_for_delivery(text)
    assert "[REDACTED]" in redacted
    if "PRIVATE KEY" not in text:
        assert text not in redacted


def test_random_fixture_matches_the_verbatim_legacy_rule():
    assert _random_token_v3("ab1cd2ef3gh4ij5")


@pytest.mark.parametrize("text", [
    "PytestUnraisableExceptionWarning",
    "Pfannschmidt",
    "0.010000000000000000208",
    "000009212225000100",
    "call-transcripts",
    "api_key: str",
    "token: Optional[str] = None",
    "token: Union[str, bytes]",
    "token: CustomType | None",
    "secret = os.environ[\"SECRET\"]",
    "secret = os.getenv(\"SECRET\")",
    "token = process.env.SESSION_TOKEN",
    "password = ${PASSWORD}",
    "password = <PASSWORD>",
    "password=example",
    "password=changeme",
    "password=\"\"",
    "4111111111111112",
    "4111111111111111.0",
])
def test_known_benign_text_has_no_false_positive(text):
    assert guard.scan_secret_char_intervals(text) == (), text


def test_an_allowlisted_assignment_never_hides_an_independent_provider_token():
    text = "token: str # AKIA1234567890ABCDEF"
    intervals = guard.scan_secret_char_intervals(text)
    assert intervals
    assert any(text[start:end].startswith("AKIA") for start, end in intervals)


def test_a_pan_before_sentence_punctuation_is_still_redacted():
    text = "Card 4111 1111 1111 1111."
    assert guard.scan_secret_char_intervals(text) == ((5, 24),)
    assert guard.redact_text_for_delivery(text) == "Card [REDACTED]."


def test_an_adjacent_numeric_field_does_not_hide_a_pan():
    text = "order 12345 4111 1111 1111 1111"
    assert guard.scan_secret_char_intervals(text) == ((12, 31),)
    assert guard.redact_text_for_delivery(text) == "order 12345 [REDACTED]"


def test_a_short_numeric_run_still_checks_its_contiguous_subspans():
    text = "12 4111 1111 1111 1111"
    assert sum(len(group) for group in text.split()) == 18
    assert guard.scan_secret_char_intervals(text) == ((3, 22),)
    assert guard.redact_text_for_delivery(text) == "12 [REDACTED]"


def test_a_decimal_excludes_only_its_own_token_from_a_numeric_run():
    text = "0.5 4111 1111 1111 1111"
    assert guard.scan_secret_char_intervals(text) == ((4, 23),)
    assert guard.redact_text_for_delivery(text) == "0.5 [REDACTED]"
    assert guard.scan_secret_char_intervals("0.010000000000000000208") == ()


def test_assignment_whitespace_and_quoted_placeholder_boundaries():
    wide = "password" + " " * 40 + "=abc1"
    quoted = 'password=" example "'
    assert guard.scan_secret_char_intervals(wide) == ((0, len(wide)),)
    assert guard.scan_secret_char_intervals(quoted) == ((0, len(quoted)),)
    assert guard.scan_secret_char_intervals('password="example"') == ()


def test_minified_assignments_and_malformed_unions_stay_linear():
    piece = "key=1;token:" + "str|" * 24 + ";"
    line = (piece * 100)[:10000]
    assert len(line) == 10000
    started = time.perf_counter()
    guard.scan_secret_char_intervals(line)
    assert time.perf_counter() - started < 0.050


def test_byte_intervals_preserve_utf8_and_invalid_byte_offsets():
    raw = b"\xff\xc3\xa9 password=abc1"
    intervals = guard.scan_secret_byte_intervals(raw)
    assert len(intervals) == 1
    start, end = intervals[0]
    assert raw[start:end] == b"password=abc1"
    assert (start, end) == (4, 17)


def test_scan_errors_fail_closed(monkeypatch):
    class BrokenScanner:
        def finditer(self, text):
            raise RuntimeError("incomplete scan")

    monkeypatch.setattr(guard, "_PROVIDER_RE", BrokenScanner())
    assert guard.scan_secret_char_intervals("ordinary") == ((0, 8),)
    assert guard.scan_secret_byte_intervals(b"ordinary") == ((0, 8),)
    assert guard.scan_secret_byte_intervals(b"") == ()


def test_real_pytest_passage_refusal_rate_is_below_half_a_percent():
    if not PYTEST_CORPUS.is_dir():
        pytest.skip("the local real-corpus receipt is not installed")
    total = refused = 0
    for path in sorted(PYTEST_CORPUS.rglob("*.py")):
        raw = path.read_bytes()
        source_id = path.relative_to(PYTEST_CORPUS).as_posix()
        intervals = guard.scan_secret_byte_intervals(raw, source_id=source_id)
        for unit in chunk_bytes(source_id, raw):
            total += 1
            refused += any(a < unit.byte_end and unit.byte_start < b for a, b in intervals)
    assert total > 1000
    rate = refused / total
    assert rate < 0.005, f"pytest refusal rate: {refused}/{total} = {100 * rate:.4f}%"


# --- names, delimiters and values that stand apart -------------------------------------------------------

SECRET = "hunter2-Correct-Horse-9"


@pytest.mark.parametrize("text", [
    f"token\n= {SECRET}", f"token\n\n=\n\n{SECRET}", f"password:\n\n{SECRET}", f"password:\r\n\r\n  {SECRET}", "password:\n\ncorrecthorse",
    f"db_password_prod\n=\n{SECRET}", f"access_token\u200b:\u00a0\u2028{SECRET}", f"password:\n  - {SECRET}", f"password =\n\n{SECRET} now",
    "api_key_v2: x", "GITHUB_TOKEN=abc", "client_secret = 'a'", "private_key = b'a\nb'", 'secret = """a\n"b"\nc"""',
    'token = "' + "".join(f"Paragraph {n} \\\" of the \u8acb\u6c42 phrase.\n\n" for n in range(40)) + '"',
    'auth_token: "never\n\nclosed \\"\n\nat all', 'token: CustomType = "first\n\nsecond"',
])
def test_an_assignment_is_followed_over_lines_and_paragraphs_to_its_end(text):
    ((start, end),) = guard.scan_secret_char_intervals("Caf\u00e9.\n\n" + text)
    assert ("Caf\u00e9.\n\n" + text)[start:end] == (text.removeprefix("db_").removeprefix("GITHUB_"))
    raw = ("Caf\u00e9.\n\n" + text).encode()
    ((a, b),) = guard.scan_secret_byte_intervals(raw)
    assert raw[a:b].decode() == text.removeprefix("db_").removeprefix("GITHUB_")


def test_a_quotation_ends_at_its_own_quote_and_the_search_goes_on_behind_it():
    text = f'password = "first \\" still\n\nsecond" and prose.\n\ntoken\n=\n{SECRET}\n\nMore prose.'
    assert guard.redact_text_for_delivery(text) == "[REDACTED] and prose.\n\n[REDACTED]\n\nMore prose."
    for text in ('token: Optional[password="hunter2"]', "secret = <password=hunter2>", "password:\n\ntoken: hunter2"):
        assert "hunter2" not in guard.redact_text_for_delivery(text), text  # what is allowed hides nothing inside it


@pytest.mark.parametrize("text", [
    'Secretary: "The committee\n\napproved it."', 'passwords: "a\nb"', "tokenizer:\n\nx1", "Secretary\n\n=\n\nx1",
    "The secret:\nnonlinearity of the benchmark", "Every token:\na budget of 4096", "api_key:\n  <YOUR_KEY_2024>", "password:\n\nexample",
    "PASSWORD=\nUSER=bob\n", "API_KEY=\nDB_HOST=\n", "secret:\n  name: x", "Password:\n\nUsername: x", "Token\n=====\n\nThe token is used.",
    "if token:\n    continue\n", "class Token:\n    x = 1\n", "token is\nhere", "password =\n\n", "token_count = 5", "secret_spans = find(x)",
    "api_keyboard: English", "api_keyboards: English", "api-keyboard = English", "apikeyboard: English",
])
def test_ordinary_text_after_a_name_is_no_value(text):
    assert guard.scan_secret_char_intervals(text) == (), text


@pytest.mark.parametrize("name", ["api_key", "api-key", "apikey", "API_KEY", "api_key_v2", "api-key-prod", "apikey1", "api_key2_prod", "api_key_"])
def test_only_a_whole_word_names_an_api_key(name):
    for text in (f"{name}: English", f"{name} = English", f'"{name}": "English"'):
        assert guard.scan_secret_char_intervals(text) == ((0, len(text)),), text


@pytest.mark.parametrize("part", [
    "password=", "password\n", "password ", "api_key-", "token: <a>;", "token: str;", 'password: "";', "token_a: b ", "token_a:", "token:\n",
    "if token:\n    x y\n", 'password="', "token: Optional[", 'token: str = "', "secret\n\n=\n\n",
])
def test_no_text_makes_the_search_slow(part):
    took = []
    for size in (20_000, 80_000):
        text = (part * size)[:size]
        started = time.perf_counter()
        guard.scan_secret_char_intervals(text)
        took.append(time.perf_counter() - started)
    assert took[1] < max(10 * took[0], 0.25), took  # linear would be 4, quadratic 16


# --- one judgment per document ---------------------------------------------------------------------------

TITLE = re.compile(r"^#[ \t]+([^\n]+)", re.M)


def previews(raw, units, segments=None, sid="a.md", cap=108):
    document = guard.guard_document(raw, source_id=sid, segments=segments)
    return guard.guard_previews(document, units, source_id=sid, title_rule=TITLE, preview_chars=cap, scope_chars=48)


def pages(*texts):
    parts = [SimpleNamespace(locator=f"pdf:page={n}", utf8_bytes=t.encode()) for n, t in enumerate(texts)]
    return parts, [SimpleNamespace(locator=p.locator, byte_start=0, byte_end=len(p.utf8_bytes)) for p in parts]


def test_intervals_are_placed_in_every_span_they_touch():
    assert guard.project_intervals(((2, 5), (8, 30)), [(0, 2), (0, 10), (4, 9), (5, 8), (10, 20), (30, 40), (3, 3)]) == (
        (), ((2, 5), (8, 10)), ((0, 1), (4, 5)), (), ((0, 10),), (), ())
    for wrong in ((5, 4), (-1, 3)):
        with pytest.raises(ValueError):
            guard.project_intervals((), [wrong])


def test_a_credential_split_between_overlapping_units_is_in_each_of_them():
    raw = ("# Caf\u00e9 \u8acb\u6c42\n\n" + "Open words. " * 30 + f"token\n\n=\n\n{SECRET}\n\n" + "More words. " * 30).encode()
    units = chunk_bytes("a.md", raw, min_bytes=60, max_bytes=120, overlap_bytes=40)
    ((a, b),) = guard.guard_document(raw, source_id="a.md").secrets
    made = previews(raw, units)
    assert raw[a:b].decode() == f"token\n\n=\n\n{SECRET}" and made.title == "Caf\u00e9 \u8acb\u6c42" and len(made.shown) == len(units)
    assert made.clean == "".join("01"[u.byte_end <= a or b <= u.byte_start] for u in units) and made.clean.count("0") >= 2
    assert not any(word in text for text in made.shown for word in ("hunter2", "Horse")) and "[REDACTED]" in "".join(made.shown)


def test_a_secret_behind_the_excerpt_and_other_bytes_are_not_clean():
    late = "Ordinary words about cranes. " * 9
    assert previews((late + f"password:\n{SECRET}").encode(), chunk_bytes("a.md", (late + f"password:\n{SECRET}").encode())).clean == "0"
    raw = b"The caf\xe9 by the harbour."
    assert previews(raw, chunk_bytes("a.md", raw)) == ("", ("The caf\ufffd by the harbour.",), "0", False)
    raw = b"# password = hunter2 of the harbour\n"  # nothing is left of the title
    made = previews(raw, chunk_bytes("a.md", raw))
    assert made == ("", ("# [REDACTED]",), "0", False)


def test_what_only_one_line_or_a_cut_shows_is_protected():
    raw = b"Card 4111 1111\n\n1111 1111 is open."
    assert guard.scan_secret_byte_intervals(raw) == ()
    assert previews(raw, chunk_bytes("a.md", raw)) == ("", ("Card [REDACTED] is open.",), "0", False)
    segments, units = pages("Card 4111 1111", "1111 1111 is open.", "Harbour.")
    assert previews(b"%PDF", units, segments, "a.pdf").clean == "001"
    raw = b"411111 1111111111_2 of the harbour"  # no card, unless it is cut
    assert guard.scan_secret_byte_intervals(raw) == () and previews(raw, chunk_bytes("a.md", raw), cap=18).shown == ("[REDACTED]\u2026",)


def test_each_guard_reads_a_document_once_as_it_is_and_once_on_one_line(monkeypatch):
    scan, redact, read = guard._scan_secret_char_intervals, chunk.redact_source_bytes_v3, []
    monkeypatch.setattr(guard, "_scan_secret_char_intervals", lambda text, sid: read.append(("delivery", len(text))) or scan(text, sid))
    monkeypatch.setattr(chunk, "redact_source_bytes_v3", lambda raw: read.append(("index", len(raw))) or redact(raw))
    raw = ("Words of the harbour.\n\n" * 400 + f"token\n= {SECRET}\n").encode()
    units = chunk_bytes("a.md", raw)
    assert len(units) > 9 and previews(raw, units).clean.endswith("0")
    whole = [(who, size) for who, size in read if size > 2000]
    assert sorted(who for who, _ in whole) == ["delivery", "delivery", "index", "index"] and len(set(whole)) == 4
    assert all(size <= 128 for _, size in read if (_, size) not in whole)  # else only excerpts that were cut
    read.clear()
    flat = b"Words of the harbour. " * 400  # it is on one line as it is
    previews(flat, chunk_bytes("a.md", flat))
    assert sorted(who for who, size in read if size > 2000) == ["delivery", "index"]


CHANGE = '<w:p><w:r><w:t>{}</w:t></w:r><w:{} w:author="Kim"><w:r><w:t>{}</w:t></w:r></w:{}></w:p>'


def word(xml, sid="a.docx"):
    from atlas.extract import extract_docx

    raw = docx(xml)
    return guard.guard_document(raw, source_id=sid, segments=extract_docx(raw).segments)


def test_a_word_file_withholds_every_paragraph_of_a_credential(monkeypatch):
    plain = "".join(f"<w:p><w:r><w:t>{t}</w:t></w:r></w:p>" for t in ("Cranes.", 'token = "alpha', "bravo", 'zulu"', "Barges."))
    assert word(plain).withheld == {f"docx:para={n}" for n in (1, 2, 3)}
    read, scan = [], guard._scan_secret_char_intervals
    monkeypatch.setattr(guard, "_scan_secret_char_intervals", lambda text, sid: read.append(text) or scan(text, sid))
    assert word(plain + CHANGE.format("The pass", "ins", f"word: {SECRET}", "ins")).withheld == {f"docx:para={n}" for n in (1, 2, 3, 5)}
    assert len(read) == len(set(read)) == 1 + 2  # the extracted text, which is also all that is there, and two readings more
    read.clear()
    word(CHANGE.format("", "ins", "Cr\u00e4nes.", "ins"))
    assert read == ["Cr\u00e4nes."]  # nothing but insertions: every reading is the extracted text or empty
    read.clear()
    leaky = word(CHANGE.format("Cr\u00e4nes. ", "ins", f"password: {SECRET}", "ins"))
    assert len(read) == len(set(read)) == 3 and leaky.withheld >= {"docx:para=0"}  # what is known already still counts
    assert leaky.joined[slice(*leaky.secrets[0])].decode() == f"password: {SECRET}"


def test_the_places_of_many_findings_in_one_change_are_exact_and_found_in_one_pass():
    from atlas.extract import extract_docx, _decode_docx_xml, _read_docx_part

    took = []
    for n in (4000, 16_000):
        raw = docx(CHANGE.format("Cr\u00e4nes. ", "ins", "caf\u00e9 password=abc1, " * n, "ins"))
        segments = extract_docx(raw).segments
        xml, (joined, _) = _decode_docx_xml(_read_docx_part(raw)[0]), chunk.derived_logical_document(segments)
        started = time.perf_counter()
        found, withheld = guard._tracked_findings(xml, segments, {"docx:para=0": 0}, "a.docx", {})
        took.append(time.perf_counter() - started)
        assert set(found) == set(guard.scan_secret_byte_intervals(joined)) and len(set(found)) == n and withheld == {"docx:para=0"}
        assert {joined[a:b] for a, b in found} == {b"password=abc1"}
    assert took[1] < max(8 * took[0], 0.25), took  # linear would be 4, quadratic 16


def test_a_search_that_fails_protects_the_whole_document(monkeypatch):
    segments, units = pages("One.", "Two.")
    changed = CHANGE.format("Cranes", "ins", " and barges", "ins")
    with monkeypatch.context() as patch:
        patch.setattr(guard, "_RunReader", lambda: 1 / 0)
        judged = word(changed)
        assert judged.secrets == ((0, len(judged.joined)),) and judged.withheld == {"docx:para=0", guard.EVERY_PART}
    monkeypatch.setattr(guard, "_scan_secret_char_intervals", lambda *_: 1 / 0)
    assert guard.guard_document(b"%PDF", source_id="a.pdf", segments=segments).secrets == ((0, 10),)
    assert guard.guard_document(b"One.", source_id="a.md").secrets == ((0, 4),) and word(changed).withheld >= {"docx:para=0", guard.EVERY_PART}
    assert previews(b"%PDF", units, segments, "a.pdf") == ("", ("[REDACTED]",) * 2, "00", True)


def test_a_search_that_failed_is_told_from_a_document_that_is_all_secret(monkeypatch):
    segments, units = pages("One.", "Two.")
    changed = CHANGE.format("Cranes", "ins", " and barges", "ins")
    secret = guard.guard_document(b"password=abc1", source_id="a.md")
    assert secret.secrets == ((0, 13),) and not secret.failed and not guard.guard_document(b"KEY=1", source_id=".env").failed
    assert not word(changed).failed and not guard.guard_document(b"%PDF", source_id="a.pdf", segments=segments).failed
    unit = chunk_bytes("a.md", b"One harbour.")
    for module, name in ((guard, "_scan_secret_char_intervals"), (chunk, "redact_source_bytes_v3"), (guard, "_excerpt")):
        with monkeypatch.context() as patch:
            patch.setattr(module, name, lambda *_: 1 / 0)
            assert previews(b"One harbour.", unit) == ("", ("[REDACTED]",), "0", True), name
            if module is guard and name != "_excerpt":
                assert word(changed).failed and guard.guard_document(b"One.", source_id="a.md") == (b"One.", {"": 0}, ((0, 4),), frozenset(), True)
        assert previews(b"One harbour.", unit) == ("", ("One harbour.",), "1", False)  # nothing of it is remembered
    with monkeypatch.context() as patch:
        patch.setattr(guard, "_RunReader", lambda: 1 / 0)
        assert word(changed).failed
    real = guard._scan_secret_char_intervals  # it fails on an excerpt that was cut, after the document was judged
    monkeypatch.setattr(guard, "_scan_secret_char_intervals", lambda text, sid: 1 / 0 if len(text) < 200 else real(text, sid))
    raw = b"Words of the harbour. " * 40
    assert not guard.guard_document(raw, source_id="a.md").failed and previews(raw, chunk_bytes("a.md", raw)).failed


def test_units_that_cannot_be_placed_are_not_shown():
    segments, units = pages("One.", "Two.")
    units[1].locator = "pdf:page=9"
    assert previews(b"%PDF", units, segments, "a.pdf") == ("", ("[REDACTED]",) * 2, "00", True)
    assert previews(b"KEY=1", chunk_bytes("a.md", b"KEY=1"), sid=".env") == ("", ("[REDACTED]",), "0", False)
