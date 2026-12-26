"""Delivery guard adversarial coverage and real-corpus false-positive receipt."""
from pathlib import Path
import time

import pytest

from atlas import _open_guard as guard
from atlas.chunk import _random_token_v3, chunk_bytes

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
