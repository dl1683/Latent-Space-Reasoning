"""Delivery guard adversarial coverage and real-corpus false-positive receipt."""
import dataclasses
from datetime import date, timedelta
import itertools
from pathlib import Path
import random
import re
import string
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


# --- numbers in tables, cards in any grouping, generated keys and print stamps ----------------------------

def test_a_table_of_prices_keeps_every_number():
    raw = b"1990-01-02,17.24,17.24,17.24,17.24"
    assert chunk.redact_source_bytes_v3(raw) == (raw, ()) and guard.scan_secret_byte_intervals(raw) == ()
    price = lambda n, k: f"{(n * 7919 + k * 104729) % 500000 / 100:.2f}"
    rows = [f"{1990 + n % 35}-{n % 12 + 1:02}-{n % 28 + 1:02}," + ",".join(price(n, k) for k in range(4)) + f",{n * 99991 % 10**9}" for n in range(10_000)]
    raw = ("Date,Open,High,Low,Close,Volume\n" + "\n".join(rows) + "\n").encode()
    assert chunk.redact_source_bytes_v3(raw) == (raw, ()) and guard.scan_secret_byte_intervals(raw) == ()
    made = previews(raw, units := chunk_bytes("prices.csv", raw), sid="prices.csv")
    assert set(made.clean) == {"1"} and len(made.shown) == len(units) > 100 and "[REDACTED]" not in "".join(made.shown)


@pytest.mark.parametrize("text", [
    "1000 2000 3000 4000", "4111 1111 1111 1112", "4111\t1111\t1111\t1112", "1000 2000 3000 4000\n1001 2001 3001 4002", "697454855\n1990-01-02", "10.0.0.1:52100/8", "52.100.200.130:44321", "22:34:56.123456789", "1.3.6.1.4.1.311.21.8.1234567.1234567", "3782  822463  10006",
    "4111,1111,1111,1112", "4111.1111,1111.1111", "4111.1111\t1111.1111", "1,234,567,890,123", "0.4111111111111111", "17.239999771118164",
])
def test_numbers_that_form_no_card_survive_both_guards(text):
    assert chunk.redact_text_v3(text) == text and guard.scan_secret_char_intervals(text) == ()


def card_with(day, rng):
    """Eight digits that are a valid card number of 16 together with the digits of `day`."""
    lead = rng.choice("3456") + "".join(rng.choices(string.digits, k=6))
    return next(f"{lead}{d}" for d in range(10) if chunk._luhn_ok(f"{lead}{d}{day.replace('-', '')}"))


def test_a_card_is_found_also_where_its_last_digits_look_like_a_date():
    rng = random.Random(33)
    for n in range(33):
        day = (date(1950, 1, 1) + timedelta(n * 1499)).isoformat()
        lead = card_with(day, rng)
        for card in (f"{lead} {day}", f"{lead}-{day}", f"{lead[:4]} {lead[4:]} {day}", f"{lead[:4]}-{lead[4:]}-{day}"):
            for before, after in (("", ""), ("card ", ", thanks"), ("id,", ",17.24"), ("a\n", "\nb")):
                raw = f"{before}{card}{after}".encode()
                assert guard.scan_secret_byte_intervals(raw) == ((len(before), len(before + card)),), raw
                assert chunk.redact_source_bytes_v3(raw)[0] == f"{before}{' ' * len(card)}{after}".encode(), raw
                made = previews(raw, chunk_bytes("a.md", raw))
                assert made.clean == "0" and day not in "".join(made.shown), raw


def test_a_card_that_ends_as_a_date_reaches_no_encoder_whatever_joins_it():
    rng, seps = random.Random(34), " -/:_."
    for n, (inner, outer) in itertools.product(range(12), itertools.product(("", *seps), seps)):
        day = (date(1950, 1, 1) + timedelta(n * 1499)).isoformat()
        lead = card_with(day, rng)
        card = f"{lead[:4]}{inner}{lead[4:]}{outer}{day}"
        for before, after in (("", ""), ("card ", ", thanks"), ("id,", ",17.24"), ("a\n", "\nb")):
            text, hidden = before + card + after, range(len(before), len(before + card))
            if (inner, outer) == (".", " "):  # a price, and the day of it
                assert chunk.redact_text_v3(text) == text and guard.scan_secret_char_intervals(text) == (), text
                continue
            shown = chunk.redact_text_v3(text)
            assert not any(shown[i].isdigit() for i in hidden), text
            assert any(a <= hidden[0] and hidden[-1] < b for a, b in guard.scan_secret_char_intervals(text)), text


@pytest.mark.parametrize("text", ["41111111 11111111", "411111 1111111111", "4111111111-111111", "4 111 1111 1111 1111"])
def test_the_index_hides_a_card_in_groups_of_any_size(text):
    assert chunk.redact_text_v3(f"card {text}, thanks") == f"card {' ' * len(text)}, thanks"
    if "-" not in text:  # so many digits joined by a hyphen are hidden whatever their sum is
        assert chunk.redact_text_v3(changed := f"card {text[:-1]}2, thanks") == changed


def test_a_long_run_of_digit_groups_is_searched_in_linear_time():
    for piece in ("4 ", "4111-", "4111111111 "):
        took = []
        for size in (40_000, 320_000):
            text = (piece * (size // len(piece) + 1))[:size]
            started = time.perf_counter()
            chunk._spaced_card_spans_v3(text)
            took.append(time.perf_counter() - started)
        assert took[1] < max(24 * took[0], 0.25), (piece, took)  # linear would be 8, quadratic 64


@pytest.mark.parametrize("eol, comma", [("\n", ","), ("\r\n", ","), ("\n", ";"), ("\n", "\t")])
def test_rows_whose_volume_and_next_date_would_form_a_card_keep_every_number(eol, comma):
    rng, days = random.Random(5), [(date(1990, 1, 2) + timedelta(n)).isoformat() for n in range(10_001)]
    rows = [comma.join((day, *(f"{rng.randrange(50_000) / 100:.2f}" for _ in range(4)), card_with(after, rng))) for day, after in itertools.pairwise(days)]
    raw = (eol.join(rows) + eol).encode()
    assert chunk.redact_source_bytes_v3(raw) == (raw, ()) and guard.scan_secret_byte_intervals(raw) == ()
    made = previews(raw, units := chunk_bytes("prices.csv", raw), sid="prices.csv")
    assert set(made.clean) == {"1"} and len(made.shown) == len(units) > 100 and "[REDACTED]" not in "".join(made.shown)
    assert "; 1990-01-03" in made.shown[0]  # one row is told from the next
    assert all(guard.is_clean_passage(raw, u.byte_start, u.byte_end) for u in units[:40])


def test_only_rows_of_a_table_are_told_apart_on_one_line():
    for text in ("card 41111111\n11111111", "a, 41111111\n11111111, b", "x,y,41111111\n11111111,z", "x,41111111\n\n11111111,y"):
        raw = text.encode()
        made = previews(raw, chunk_bytes("a.md", raw))
        assert "11111111" not in "".join(made.shown) and "0" in made.clean, text


@pytest.mark.parametrize("before, after, rows", [
    ("1990-01-02,17.24,41111111", "1990-01-03,17.25,5", True), ("1990-01-02,AAPL,17.24,41111111", "1990-01-03,AAPL,17.25,5", True),
    ("1990-01-02 10:00:00;1.5;;5", "1990-01-02 10:01:00;1.5;2;6", True), ('999,"1,5",5', '1000,"1,6",6', True), ("1990-01-02|$5|-3%|1e5", "1990-01-03|$6|4%|2", True),
    ("Kim paid,by card,41111111", "11111111,on Monday,thanks", False), ("x,y,41111111", "11111111,z,w", False), ("3, 4, 41111111", "11111111, 5, 6", False),
    ("a,41111111", "11111111,b", False), ("1,2,41111111", "11111111,2,3", False), ("5,on,at,41111111", "6,by,to,5", False),
    ("1990-01-02,1,2", "5,1,2", False), ("1990-01-02,paid by card,3,4", "1990-01-03,paid by card,3,4", False), ("1,2,3", "1,2,3,4", False)])
def test_what_two_rows_of_a_table_are(before, after, rows):
    assert guard._are_rows(before, after) is rows
    assert guard._row_breaks(f"{before}\r\n{after}\n") == ({len(before)} if rows else set())


@pytest.mark.parametrize("cut", [4, 6, 8, 10, 12, 13, 15])
@pytest.mark.parametrize("eol", ["\n", "\r\n", " \n  "])
@pytest.mark.parametrize("before, after", [
    ("Kim paid,by card,", ",on Monday,thanks"), ("Kim paid, by card, ", ", on Monday, thanks"), ("a;b;", ";c;d"), ("x,y,", ",z,w"),
    ("Kim paid ", " on Monday"), ("The first line of prose, here.\nPaid,with,", ",as,said\nand, so, on")])
def test_a_card_that_prose_breaks_is_hidden_and_never_given(before, after, cut, eol):
    card = "4111111111111111"
    text = f"{before}{card[:cut]}{eol}{card[cut:]}{after}"
    raw, middle = text.encode(), len(before) + cut + len(eol)
    made = previews(raw, units := chunk_bytes("a.md", raw))
    assert len(units) == 1 and made.clean == "0" and not re.search("[0-9]", "".join(made.shown)), made
    assert not any(guard.is_clean_passage(raw, *span) for span in ((0, len(raw)), (0, middle), (middle, len(raw)), (0, middle - len(eol))))
    assert guard.scan_secret_byte_intervals(raw) == ((len(before), len(text) - len(after)),)  # so it cannot be opened either


@pytest.mark.parametrize("text", [
    "Deposits\n41111111\n11111111\n", "41111111\n11111111", "30000001 begun 41111111\n11111111 done", "1990-01-02,17.24,41111111\n1990-01-03,17.25,5",
    "Kim paid 41111111\n\n11111111 in all", "Kim paid 41111111\n11111112 in all", "Kim paid 1.41111111\n11111111 in all"])
def test_numbers_on_lines_of_a_list_or_a_log_can_still_be_opened(text):
    assert guard.scan_secret_char_intervals(text) == ()


def test_a_card_in_pieces_beside_a_passage_keeps_it_back_and_a_secret_or_a_stamp_does_not():
    prose = "".join(f"Line {n} tells of cranes, barges, and of the harbour.\n" for n in range(20))
    for left, right in (("41111111", "11111111"), ("4111 11", "11 11111111"), ("411111", "1111111111"), ("4111111111111", "111"), ("41111111\n1111", "1111")):
        raw, at = f"{prose}4 of {left}\n{right} was paid\n{prose}".encode(), len(f"{prose}4 of {left}\n")
        for span in ((0, at), (at, len(raw)), (at - 9, at), (at, at + 9)):
            assert not guard.is_clean_passage(raw, *span), (left, span)
        assert guard.is_clean_passage(raw, 0, len(prose)) and guard.is_clean_passage(raw, raw.index(b"was"), len(raw))
    for near in ("password = 'hunter2-Correct-Horse-9'", "password: hunter2-Correct-Horse-9", "password: str", "4111 1111 1111 1111", "card 41111111\n11111111.",
                 "lotter on DSKJLZT7X2PROD with CFR"):
        raw = f"{prose}{near}\n{prose}".encode()
        assert guard.is_clean_passage(raw, 0, len(prose)) and guard.is_clean_passage(raw, len(raw) - len(prose), len(raw)), near


MIXED = next(f"4111/11.11.11/1111-111{d}" for d in range(10) if chunk._luhn_ok(f"41111111111111111{d}"))  # as in `test_visual_open.py`


@pytest.mark.parametrize("before, after", [("", ""), ("card ", " here"), ("id,", ",17.24"), ("2024/", "/x"), ("x-", "."), ("1990-01-02,17.24\n", "\n")])
def test_a_card_with_mixed_separators_is_hidden_and_never_certified(before, after):
    text = f"{before}{MIXED}{after}"
    raw, hidden = text.encode(), range(len(before), len(before + MIXED))
    assert not any(chunk.redact_source_bytes_v3(raw)[0][i:i + 1].isdigit() for i in hidden)
    assert any(a <= hidden[0] and hidden[-1] < b for a, b in guard.scan_secret_byte_intervals(raw))
    made = previews(raw, chunk_bytes("a.md", raw))
    assert "0" in made.clean and "1111" not in "".join(made.shown)


WRAPPED = ["4111 1111\n1111 1111", "4111-1111\n1111-1111", "4111 1111 1111\r\n1111", "4111\n  1111 1111 1111", "4111-1111-\n1111-1111", "3782 822463\n10005", "3782\n822463 10005",
           "3782-822463\n10005"]


@pytest.mark.parametrize("card", WRAPPED)
def test_a_card_that_runs_over_a_line_break_is_found_by_both_guards(card):
    for before, after in (("", ""), ("pay with ", " today"), ("12 ", " 34")):
        text = f"{before}{card}{after}"
        assert any(a <= len(before) and len(before + card) <= b for a, b in guard.scan_secret_char_intervals(text)), text
        shown = chunk.redact_text_v3(text)
        assert not any(shown[i].isdigit() for i in range(len(before), len(before + card))), text
        assert not guard.is_clean_passage(f"{text}\nmore".encode(), 0, len(text))
        assert not guard.is_clean_passage(f"{text}\nmore".encode(), 0, text.index("\n") + 1)  # nor is one half of it
    assert guard.is_clean_passage(b"One harbour.\n" + card.encode(), 0, 13)


def test_a_search_of_a_passage_that_fails_finds_something(monkeypatch):
    assert guard.is_clean_passage(b"One harbour.", 0, 12)
    monkeypatch.setattr(chunk, "redact_source_bytes_v3", lambda raw: 1 / 0)
    assert not guard.is_clean_passage(b"One harbour.", 0, 12)


@pytest.mark.parametrize("groups", [("4111", "1111", "1111", "1111"), ("5555", "5555", "5555", "4444"), ("3782", "822463", "10005")])
def test_a_valid_card_is_found_across_every_separator_and_beside_other_fields(groups):
    seps = [(s,) * (len(groups) - 1) for s in (" ", "  ", "\t", "-", ".", ",", "_", "/", ":")]
    seps += [("-", " ", "\t")[:len(groups) - 1], (",", "-", ".")[:len(groups) - 1]]
    for sep, (before, after) in itertools.product(seps, (("", ""), ("1990-01-02,", ",17.24"), ("x;", "\n"), ("12 ", " 34"), ("Card ", "."))):
        card = "".join(g + s for g, s in zip(groups, (*sep, "")))
        text, hidden = before + card + after, range(len(before), len(before + card))
        shown = chunk.redact_text_v3(text)
        assert not any(shown[i].isdigit() for i in hidden), text
        found = guard.scan_secret_char_intervals(text)
        assert not any(text[i].isdigit() and not any(a <= i < b for a, b in found) for i in hidden), text
    text = "id,4111111111111111,17.24"
    assert chunk.redact_text_v3(text) == "id," + " " * 16 + ",17.24" and guard.scan_secret_char_intervals(text) == ((3, 19),)


STAMP = "DSKJLZT7X2PROD"


def test_a_print_stamp_passes_only_where_it_stands_alone():
    for text in (f"lotter on {STAMP} with CFR", f"{STAMP}\n", f"({STAMP}), {STAMP}."):
        assert chunk.redact_text_v3(text) == text and guard.scan_secret_char_intervals(text) == (), text
    assert not chunk.is_secret_like(STAMP, version=3) and chunk.is_secret_like(STAMP, version=2)
    for text in (f"token={STAMP}", f"token: {STAMP}", f"api_key = '{STAMP}'", f"password:\n  {STAMP}", f"auth: {STAMP}", f"x_{STAMP}", f"{STAMP}-a", f"{STAMP}==",
                 "AKIAX7BCDEF2GHIJKLMN", "ABCDEF1ABC2DEF"):
        core = STAMP if STAMP in text else text
        assert core not in chunk.redact_text_v3(text), text
        if core == STAMP:
            assert core not in guard.redact_text_for_delivery(text), text
    assert chunk.is_secret_path_v3(f"notes/{STAMP}.md")  # the names of files are judged as before


def test_generated_keys_are_found_by_both_guards_and_older_rules_stay_as_they_were():
    rng = random.Random(23)
    keys = ["".join(rng.choices(string.ascii_letters + string.digits, k=rng.randint(16, 40))) for _ in range(5000)]
    assert sum(map(chunk._random_body_token_v3, keys)) / len(keys) > 0.99
    key = next(k for k in keys if chunk._random_body_token_v3(k) and not _random_token_v3(k) and k.isalnum())
    assert key not in chunk.redact_text_v3(f"see {key} here") and guard.redact_text_for_delivery(f"see {key} here") == "see [REDACTED] here"
    assert not any(map(chunk._random_body_token_v3, ("PytestUnraisableExceptionWarning", "getHttpResponseFromServer", "a" * 40, "0123456789" * 3)))
    for version in (1, 2):  # what an index of an older version hides and finds
        assert chunk.scrub_secret_spans("1990-01-02,17.24,17.24,17.24,17.24 x", version=version).strip() == ("1990-01-02,17.24,17.24,17.24,17.24 x" if version == 1 else "x")


# --- excerpts of a large raw file ------------------------------------------------------------------------

CAPS = {"preview_chars": 108, "scope_chars": 48}
PROSE = "the harbour crane was looked at by two of them in spring,\nand (as told) it was open: 17.24 of 1,200 parts.\n"


def whole_and_near(raw, units, sid="a.md"):
    whole = guard.guard_previews(guard.guard_document(raw, source_id=sid), units, source_id=sid, title_rule=None, **CAPS)
    return whole, guard._raw_previews(raw, units, source_id=sid, **CAPS)


def unit_of(raw, start, end):
    return chunk.RawUnit("a.md", "v", start, end, "", raw[start:end].decode("utf-8", "replace"))


@pytest.fixture
def small_files_count_as_large(monkeypatch):
    monkeypatch.setattr(guard, "_WHOLE_SCAN_BYTES", 2000)
    monkeypatch.setattr(guard, "_CUT_BYTES", 300)


FAMILIES = [
    "sk-abcdefghij0123456789", "ghp_abcdefghijkl0123", "AKIAIOSFODNN7EXAMPLE", "xoxb-123456-abcdef", "Bearer abcdefghijklmnopqrstuvwxyz",
    "eyJabcdefgh.abcdefgh.abcdefgh", "ab1cd2ef3gh4ij5", "deadbeefcafebabe1234", "DSKJLZT7X2PROD", "= DSKJLZT7X2PROD", "4111111111111111",
    "4111 1111 1111 1111", "4111-1111 1111-1111", "3782 822463 10005", "4111/11.11.111/1111-13", "41111111 1990-01-02", "411111 1111111111",
    "4111 1111\n1111 1111", "card 411111111111\r\n1111", "Card 4111 1111\n\n1111 1111", "4111\u200b1111\u00a01111 1111",
    "1990-01-02,17.24,4111\n1111,1990-01-03,17.25", "2024-01-02T03:04:05Z 192.168.1.1:8080", "9" * 700, "1111 " * 90, "caf\u00e9 \u8acb\u6c42 \u20ac5",
]


@pytest.mark.parametrize("text", FAMILIES, ids=range(len(FAMILIES)))
def test_near_a_passage_is_found_what_is_found_there_in_the_whole_file(small_files_count_as_large, text):
    near = 0
    for eol, mark, at in itertools.product(("\n", "\r\n", " \n\n"), ("(", "| ", "abc ", "# ", " \tharbour ", "information "), (0, len(text) // 2, len(text))):
        seam = text[:at] + eol + mark + text[at:]  # a place to cut before, in and behind it
        raw = (PROSE * 12 + "it was " + seam + eol + "of " + text + " more\n" + PROSE * 12).encode()
        start = raw.index(b"it was " + seam.encode()[:8])
        end = start + len(("it was " + seam + eol).encode())
        units = [unit_of(raw, *span) for span in ((start, end), (start - 40, start + 12), (end, end + 60), (0, 80), (end - 1, len(raw)))
                 if (raw[span[0]] & 0xC0) != 0x80 and (raw[span[1]:span[1] + 1] or b" ")[0] & 0xC0 != 0x80]
        for some in (units, units[:1]):
            near += guard._neighborhoods(raw, some, "a.md") is not None
            whole, (made, judged_whole) = whole_and_near(raw, some)
            assert made == whole and (not judged_whole or "0" not in whole.clean), (eol, mark, at)
    assert near or len(text) > 299  # what is longer than the way to a cut has none


def test_neighborhoods_of_a_large_file_are_cut_at_sure_places_and_never_joined():
    raw = (PROSE * 1200 + "the key AKIAIOSFODNN7EXAMPLE of it\n" + PROSE * 1200).encode()
    at = raw.index(b"the key AKIA")
    units = [unit_of(raw, *span) for span in ((at, at + 60), (20, 300), (at + 20, at + 400), (len(raw) - 100, len(raw)))]
    windows = guard._neighborhoods(raw, units, "a.md")
    assert len(raw) > 64 * 1024 and len(windows) == 3 and windows[0][0] == 0 and windows[-1][1] == len(raw)
    assert all(b - a <= 2 * 4096 + 500 for a, b in windows) and all(raw[a - 1:a] in (b"", b"\n") for a, _ in windows)
    whole, (made, judged_whole) = whole_and_near(raw, units)
    assert made == whole and not judged_whole and made.clean == "0101" and "[REDACTED]" in made.shown[0]


@pytest.mark.parametrize("far", [
    'token="', "client_secret:", "accessToken =", "API-KEY-2:", "apikeyabc = x", "passwd\u200b\n=\n", '"private_key" : 1', "secret_ke:", "\u017fecret:",
    "-----BEGIN PRIVATE KEY-----", "-----BEGIN\\u0020RSA", "\ntoken:\n  a\n  b\n",
])
def test_a_file_with_the_beginning_of_what_has_no_sure_end_is_read_whole(far):
    raw = (PROSE * 700 + far + "\n" + PROSE * 700).encode()
    units = [unit_of(raw, len(raw) - 9000, len(raw) - 8000)]
    assert guard._neighborhoods(raw, units, "a.md") is None
    whole, (made, _) = whole_and_near(raw, units)
    assert made == whole


@pytest.mark.parametrize("anchor", [
    "Bearer " + "a" * 20, "AKIA company", "akiable of it", "apikeyabc of it", "deadbeef of it", "bcdfghjklm of it",
])
def test_a_word_that_is_itself_protected_is_no_place_to_cut(monkeypatch, anchor):
    seam = f"x\nA sk-test  \n \t {anchor}".encode()  # what is found on both sides of the white space is joined over it
    far, prose = b"\n" + b"- 1 of it\n" * 900, (PROSE * 700).encode()  # no line of `far` is a place to cut
    raw = prose + seam + far + prose
    at = raw.index(b"  \n \t ")
    units = [unit_of(raw, at, at + 2)]
    whole, (made, judged_whole) = whole_and_near(raw, units)
    assert guard._neighborhoods(raw, units, "a.md") is None
    assert made == whole == ("", ("[REDACTED]",), "0", False) and not judged_whole
    monkeypatch.setattr(guard, "_CUT_RE", re.compile(rb"\n(?=[ \t]*(?:[A-Za-z]{1,11} |[#();<>|{}*]))"))  # any short word: it is lost
    assert guard._neighborhoods(raw, units, "a.md") and guard._raw_previews(raw, units, source_id="a.md", **CAPS)[0].clean == "1"


def test_a_large_file_without_sure_cuts_is_read_whole():
    raw = (PROSE * 1400).encode()
    size, one = len(raw), [unit_of(raw, 70_000, 70_500)]
    assert guard._neighborhoods(raw, one, "a.md") and guard._neighborhoods(raw[:65_536], [unit_of(raw, 9000, 9500)], "a.md") is None
    assert guard._neighborhoods(raw, one, "a.pdf") is None
    for start, end in ((-1, 9), (9, 9), (9, 8), (size - 1, size + 1)):
        assert guard._neighborhoods(raw, [*one, dataclasses.replace(one[0], byte_start=start, byte_end=end)], "a.md") is None
    for wrong in ({"kind": "derived"}, {"locator": "pdf:page=1"}):
        assert guard._neighborhoods(raw, [dataclasses.replace(one[0], **wrong)], "a.md") is None
    for near in ("\u0664", "\u00b2"):  # a digit, but none of ASCII
        assert guard._neighborhoods(raw[:69_000] + near.encode() + raw[69_000:], one, "a.md") is None
        assert guard._neighborhoods(raw[:9000] + near.encode() + raw[9000:], one, "a.md") is not None
    assert guard._neighborhoods(raw[:9000] + b"\xff" + raw[9000:], one, "a.md") is None
    assert guard._neighborhoods(raw.replace(b"\nand (", b"\n\t indeed (").replace(b"\nthe ", b"\ninformation "), one, "a.md")
    assert guard._neighborhoods(raw.replace(b"\nand (", b"\n- and (").replace(b"\nthe ", b"\nundoubtedly, "), one, "a.md") is None


@pytest.mark.parametrize("before, after, sure", [
    (1, 4085, True), (9, 4096, True), (1, 4096, True), (4096, 1, True), (0, 100, False), (4097, 100, False), (100, 0, False), (100, 4097, False),
])
@pytest.mark.parametrize("anchor", [b"information ", b" \t" * 300 + b"information ", b"("], ids=["word", "indented", "mark"])
def test_how_far_a_cut_may_be_does_not_limit_what_is_read_after_it(before, after, sure, anchor):
    """The only cuts are inside the passage and `before` and `after` bytes from it; the word that makes them sure may reach further."""
    filler = b"- 1 of it\n" * 7000  # no line of it is a place to cut
    passage = b"x" * 1000 + b"\n(" + b"x" * 1000
    lead, tail = anchor + b"x" * 5000, b"x" * (after - 1) + b"\n" if after else b""
    if after == 0:  # the passage itself ends with the line break
        passage = passage[:-1] + b"\n"
    raw = filler + b"\n" + lead[:before].ljust(before, b"x")
    if before < len(anchor):  # the word begins before the passage and ends in it
        passage = anchor[before:] + passage
    start = len(raw)
    raw += passage + tail + anchor + b"of it\n" + filler
    windows = guard._neighborhoods(raw, [unit_of(raw, start, start + len(passage))], "a.md")
    assert windows == (((start - before, start + len(passage) + after),) if sure else None)
    whole, (made, _) = whole_and_near(raw, [unit_of(raw, start, start + len(passage))])
    assert made == whole


def test_only_a_whole_judgment_that_finds_nothing_tells_a_file_is_free_of_secrets(monkeypatch):
    raw = (PROSE * 1400).encode()
    near, small = [unit_of(raw, 70_000, 70_500)], [unit_of(raw, 0, 500)]
    assert whole_and_near(raw, near)[1][1] is False and whole_and_near(raw[:9000], small)[1][1] is True
    assert whole_and_near(raw[:9000] + b"\nAKIAIOSFODNN7EXAMPLE\n", small)[1][1] is False
    assert whole_and_near(raw[:9000] + b"\n4111 1111\n\n1111 1111\n", small)[1][1] is False  # a card on one line only
    assert whole_and_near(raw[:9000], small, ".env")[1] == (guard.GuardedPreviews("", ("[REDACTED]",), "0"), False)
    real = guard._folded_cards
    for text, units in ((raw, [*near, *small]), (raw[:9000], small)):  # near them, and all of it
        calls = []
        monkeypatch.setattr(guard, "_folded_cards", lambda joined: calls.append(1) or (real(joined) if len(calls) == 1 < len(units) else 1 / 0))
        made, free = guard._raw_previews(text, units, source_id="a.md", **CAPS)
        assert made == ("", ("[REDACTED]",) * len(units), "0" * len(units), True) and not free and len(calls) == len(units)
