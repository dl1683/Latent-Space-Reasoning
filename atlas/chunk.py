"""Parser-free content-defined / anchored chunking for arbitrary byte/text inputs.

Zero domain regexes, zero ASTs, zero schema parsers. Operates identically across
prose, source code, personal logs, configs, and regulatory filings.
"""
from __future__ import annotations

import codecs
from collections import Counter
import contextlib
from dataclasses import dataclass, field
import functools
import hashlib
import itertools
import math
import operator
import os
from pathlib import Path
import re
import stat
import struct
import sys
from typing import Any, BinaryIO, Callable, Iterable, Iterator, Mapping
import warnings

import numpy as np

from .extract import MAX_CONTAINER_BYTES as _MAX_CONTAINER_BYTES

# Lexical tokenizer versions, each fixed per lineage and frozen bit-for-bit once shipped. v1 is the
# legacy grammar (persisted v1/v2-format snapshots and the HashingEncoder); v2 is the span-first
# numeric-aware grammar; v3 is the v2 grammar over a position-preserving custody redaction (calendar-
# year runs kept, length-normalized random-token rule) that snapshot builds apply to WHOLE sources.
# CURRENT is only the default for fresh builds: validators accept every SUPPORTED version.
TOKENIZER_VERSION_V1 = 1
TOKENIZER_VERSION_V2 = 2
TOKENIZER_VERSION_V3 = 3
SUPPORTED_TOKENIZER_VERSIONS = (TOKENIZER_VERSION_V1, TOKENIZER_VERSION_V2, TOKENIZER_VERSION_V3)
TOKENIZER_VERSION_CURRENT = TOKENIZER_VERSION_V3

# Minimal domain-agnostic function-word stoplist for rare-term sparse signatures.
_STOPWORDS_V1 = frozenset(
    """
    a an the is are was were be been being of in to for on at by with from as or
    and that this these those it its he she they them his her their what which
    who whom whose when where why how do does did can could would should may
    might will shall into over under after before between during about against
    through not no nor but if then than so such also very just only more most
    have has had all any some each other more there here out up down off
    """.split()
)
# v2 keeps polarity / direction / boundary words: they flip or bound the meaning of a query.
_STOPWORDS_V2 = _STOPWORDS_V1 - frozenset(
    ("not", "no", "nor", "up", "down", "off", "over", "under", "before", "after", "against")
)

_TOKEN_RE_V1 = re.compile(r"[a-z0-9_]+")
# v2 span grammar: spans are extracted BEFORE lowercasing (so non-ASCII letters/digits that
# lowercase into ASCII never smuggle in), then each whole span is classified once.
_SPAN_RE_V2 = re.compile(r"[$€£¥]?[\w.,%]+")
_GROUPED_FULL_V2 = re.compile(r"[0-9]{1,3}(?:,[0-9]{3})+(?:\.[0-9]+)?(?:[a-z_]+)?%?", re.ASCII)
_DOTTED_FULL_V2 = re.compile(r"[a-z_]*[0-9]+(?:\.[0-9]+){1,2}(?:[a-z_]+)?%?", re.ASCII)
_SIMPLE_FULL_V2 = re.compile(r"[a-z0-9_]+%?", re.ASCII)
_FALLBACK_ASCII_V2 = re.compile(r"[a-z0-9_]+", re.ASCII)

# Credential custody (shared by every lexical consumer; engine re-exports these).
_HEX_RUN = re.compile(r"[0-9a-f]+")
_SECRET_PREFIXES = ("sk_", "sk-", "pk_", "pk-", "rk_", "rk-", "ghp_", "gho_", "ghs_", "xoxb_", "xoxp_", "akia")
_SECRET_PREFIX_RE = re.compile(r"(?:^|_|[^\w])(?:sk[_-]|pk[_-]|rk[_-]|ghp_|gho_|ghs_|xoxb_|xoxp_|akia)")
# v2 credential SHAPES (one matcher for terms, spans and paths): Stripe-like `sk|pk|rk_live_` /
# `_test_` + ANY key character (`sk_live_abcdefgh`, `sk_test_utils`: the v1 path protection), `sk-live` / `sk-test`, `sk-` + >= 10 key chars, hyphenated
# `pk-` / `rk-` + >= 4 key chars (`pk-test-...`, `rk-live-...`: the v1 path protection), GitHub/Slack/AWS prefixes, and `api[_-]?key` only with an assignment + value, a glued >= 3-char alnum
# value, or a `_`/`-` digit-bearing suffix of >= 6 chars. Plain identifiers (`sk_learn`, `pk_id`,
# `rk_step_size`, `rk_test.py`, `api_key_loader`) never match. Every quantifier is bounded, so a hostile run of
# repeated prefixes stays linear.
_SECRET_PREFIX_RE_V2 = re.compile(
    r"(?<![a-z0-9])(?:"
    r"(?:sk|pk|rk)_(?:live|test)_[a-z0-9]"
    r"|sk-(?:live|test)(?![a-z0-9])"
    r"|sk-[a-z0-9_\-]{10}"
    r"|[pr]k-[a-z0-9_\-]{4}"
    r"|gh[pos]_|xox[bp]_|akia"
    r"|api[_-]?key(?:[a-z0-9_\-]{0,64}[ \t]{0,4}[=:][ \t]{0,4}[^\s=:]|[a-z0-9]{3}|[_-](?=[a-z0-9]{0,64}[0-9])[a-z0-9]{6})"
    r")",
    re.IGNORECASE,
)
# v2 pass 0: `api_key = value` style assignments (the `=` never joins a run, so it is matched on text).
_API_KEY_ASSIGN_RE_V2 = re.compile(
    r"(?<![A-Za-z0-9])api[_-]?key[A-Za-z0-9_\-]{0,64}[\"']?[ \t]{0,4}[=:][ \t]{0,4}[\"']?[^\s\"',;]{1,512}[\"']?",
    re.IGNORECASE,
)
# v2 pass 0: space/tab-grouped card numbers: a whole run of >= 4 four-digit groups (a 4-digit number
# before a card never shifts the window and strands its tail; a row of 4+ years goes too) or 4-6-5,
# with ANY run of spaces/tabs between groups (`4111  1111`, `4111\t\t1111`). Separators and digits are
# disjoint and the group repeat is bounded, so a hostile long run is consumed in linear time. Only a
# word character blocks the left edge: a CSV/JSON delimiter (`,` `;` `(` `"` `'` `.`) right before the
# card never shields it (`col,4111 1111  1111\t1111,next`).
_SPACED_PAN_RE_V2 = re.compile(
    r"(?<![A-Za-z0-9_])[0-9]{4}(?:(?:[ \t]+[0-9]{4}){3,15}|[ \t]+[0-9]{6}[ \t]+[0-9]{5})(?![A-Za-z0-9_])"
)
# Structured numerics exempt from the >= 12-digit card rule: dotted-quad IPv4 (octets 0..255) and ISO
# date-times (`YYYY-MM-DD` then `T`, `:` or `-`, then `HH:MM[:SS[.f{1,9}]]`, then optional `Z` or
# `[+-]HH:MM`). `_ISO_TS_EMBED_RE` finds the same shape inside a longer run/span, anchored on both
# sides so no glued digit or letter rides the exemption; every scrub pass and the v2 tokenizer exempt
# exactly those calendar-constrained characters and judge the rest of the span as usual.
_IPV4_RE = re.compile(r"(?:(?:25[0-5]|2[0-4][0-9]|1[0-9]{2}|[1-9]?[0-9])\.){3}(?:25[0-5]|2[0-4][0-9]|1[0-9]{2}|[1-9]?[0-9])")
_ISO_TS_PATTERN = (
    r"(?:19|20)[0-9]{2}-(?:0[1-9]|1[0-2])-(?:0[1-9]|[12][0-9]|3[01])[t:\-]"
    r"(?:[01][0-9]|2[0-3]):[0-5][0-9](?::[0-5][0-9](?:\.[0-9]{1,9})?)?"
    r"(?:z|[+\-](?:[01][0-9]|2[0-3]):[0-5][0-9])?"
)
_ISO_TS_RE = re.compile(_ISO_TS_PATTERN, re.ASCII | re.IGNORECASE)
_ISO_TS_EMBED_RE = re.compile(r"(?<![A-Za-z0-9])" + _ISO_TS_PATTERN + r"(?![A-Za-z0-9])", re.ASCII | re.IGNORECASE)


def has_secret_prefix_v2(text: str) -> bool:
    """True when `text` carries a v2 credential shape (see `_SECRET_PREFIX_RE_V2`)."""
    return _SECRET_PREFIX_RE_V2.search(text) is not None


# The ONE explicitly supported calendar-version shape (vYYYY.MM.DD[.n] / vYYYY.MMDD.n[.n]): its digit
# groups would otherwise sum past the 12-digit card-number rule.
_DATE_VER_RE = re.compile(
    r"v(?:19|20)[0-9]{2}\.(?:(?:0[1-9]|1[0-2])\.(?:0[1-9]|[12][0-9]|3[01])"
    r"|(?:0[1-9]|1[0-2])(?:0[1-9]|[12][0-9]|3[01])\.[0-9]{1,4})(?:\.[0-9]{1,6})?",
    re.ASCII | re.IGNORECASE,
)
_SEG_SPLIT_RE = re.compile(r"[=_/\-:.,]+")
# v2 scrubber pass 1: maximal connector-joined runs, and inside them the numeric sub-runs
# (one >= 12-digit segment, or connector-grouped digits) with an attached `v` and full suffix.
_RUN_RE = re.compile(r"[A-Za-z0-9_]+(?:[._\-:,/]+[A-Za-z0-9_]+)*")
_NUM_SUBRUN_RE = re.compile(
    r"(?:^|(?<=[._\-:,/]))(?:v(?=[0-9]))?(?:[0-9]{12,}|[0-9]+(?:[._\-:,/]+[0-9]+)+)[A-Za-z0-9]*(?=$|(?=[._\-:,/]))",
    re.IGNORECASE,
)
_PREFIX_SPAN_RE_V2 = re.compile(
    r"(?<![A-Za-z0-9_])(?:sk[_-]|pk[_-]|rk[_-]|ghp_|gho_|ghs_|xoxb_|xoxp_|akia|api[_-]?key)[A-Za-z0-9_\-]*",
    re.IGNORECASE,
)
_WIDE_SPAN_RE_V2 = re.compile(r"[$€£¥]?[\w.,:/+\-]+")


@dataclass(frozen=True)
class RawUnit:
    """One parser-free span from a source document (internal staging record, never a public pointer).

    `kind == "raw"`: `[byte_start, byte_end)` are raw file byte offsets and `sha256` hashes those raw
    bytes. `kind == "derived"` (a PDF / DOCX / XLSX container unit): the SAME three slots privately carry the
    UTF-8 span `[utf8_start, utf8_end)` inside the extracted text of `locator` and its
    `derived_span_sha256`, bound to the container by `file_sha256` (full 64-hex) and the pinned
    `extractor_spec_sha256`; they are never raw file offsets (`snapshot.DerivedPointer` exposes them
    under their derived names only)."""

    source_id: str
    source_version: str
    byte_start: int
    byte_end: int
    sha256: str
    text: str
    line_start: int = 0  # 1-indexed inclusive line span (0 = unknown; always 0 for derived units)
    line_end: int = 0
    kind: str = "raw"
    locator: str = ""
    file_sha256: str = ""
    extractor_spec_sha256: str = ""

    def __post_init__(self) -> None:
        # Index view only: a stray NUL (e.g. an admitted `.txt`) reads as one space, 1-for-1, for every
        # dense / lexical consumer, including `dataclasses.replace(u, text=...)` after redaction. The
        # pointer (`byte_start`, `byte_end`, `sha256`) stays bound to the exact raw bytes.
        if "\x00" in self.text:
            object.__setattr__(self, "text", self.text.replace("\x00", " "))


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _check_tokenizer_version(version: Any) -> int:
    """Exact int in SUPPORTED_TOKENIZER_VERSIONS (bool, float, str, None, other ints raise ValueError)."""
    if type(version) is not int or version not in SUPPORTED_TOKENIZER_VERSIONS:
        raise ValueError(f"unsupported tokenizer version {version!r} (expected int 1, 2 or 3)")
    return version


def _shannon_bits(seg: str) -> float:
    n = float(len(seg))
    return -sum((cnt / n) * math.log2(cnt / n) for cnt in Counter(seg).values())


# A number, date or time with at most 11 digits beside those of a decimal: no v3 rule finds a secret in one.
_FEW_DIGITS_RE_V3 = re.compile(r"[0-9\-:/]{1,11}|[0-9]{1,11}\.[0-9]+")


def is_secret_like(term: str, *, version: int = TOKENIZER_VERSION_V1) -> bool:
    """Credential-shaped or high-entropy: key prefixes, long hex runs, or random-looking segments.

    v2 matches credential SHAPES instead of bare prefixes (`_SECRET_PREFIX_RE_V2`: Stripe-like
    `sk|pk|rk_live_` / `_test_` + any key character, `sk-` + >= 10 chars, `api[_-]?key` only with a value), rejects card-like
    numerics (all-digit segments summing to >= 12 digits, after an optional leading `v` and trailing
    letter-led suffix) except the `_DATE_VER_RE` calendar version, dotted-quad IPv4 and ISO date-times,
    and treats a long hex run as secret only when it carries a-f letters or reaches 12 characters (so
    <= 11-digit integers stay searchable).
    v3 judges numbers field by field (`_numeric_secret_v3`), lets a bare print stamp pass (`_STAMP_RE_V3`)
    and adds the random-token rules (`_random_body_token_v3`)."""
    _check_tokenizer_version(version)
    if version == TOKENIZER_VERSION_V3 and _FEW_DIGITS_RE_V3.fullmatch(term):
        return False
    low = term.lower()
    if version == TOKENIZER_VERSION_V1:
        if low.startswith(_SECRET_PREFIXES) or _SECRET_PREFIX_RE.search(low) is not None:
            return True
        for seg in _SEG_SPLIT_RE.split(low):
            if not seg:
                continue
            if seg.startswith(_SECRET_PREFIXES):
                return True
            if len(seg) >= 8 and _HEX_RUN.fullmatch(seg):
                return True
            if len(seg) >= 10 and sum(c in "aeiouy" for c in seg) < 0.2 * len(seg):
                return True
            if len(seg) >= 14 and _shannon_bits(seg) >= 3.85:
                return True
        return False
    if has_secret_prefix_v2(low):
        return True
    if _DATE_VER_RE.fullmatch(low) or _ISO_TS_RE.fullmatch(low):
        return False
    v3 = version >= TOKENIZER_VERSION_V3
    if v3 and len(low) < 8:  # no rule below reads fewer characters
        return False
    if v3 and _STAMP_RE_V3.fullmatch(term):
        return False
    # An embedded ISO date-time is exempt; the rest of the term is still judged (masked to a separator).
    if "-" in low:
        low = _ISO_TS_EMBED_RE.sub("/", low)
    if (len(low) > 11 and _numeric_secret_v3(low)) if v3 else _numeric_secret_v2(low):  # v3 takes 12 digits or more
        return True
    if v3:
        low = _DECIMAL_RE_V3.sub(r"\1", low)
    for seg in (s for s in _SEG_SPLIT_RE.split(low) if s):
        if not seg.isascii():  # `geschäftsführer`: its ASCII runs are judged alone (pass 1, per token)
            continue
        if len(seg) >= 8 and _HEX_RUN.fullmatch(seg) and (any(c in "abcdef" for c in seg) or len(seg) >= 12):
            return True
        if not seg.isdigit() and len(seg) >= 10 and sum(c in "aeiouy" for c in seg) < 0.2 * len(seg):
            return True
        if len(seg) >= 14 and _shannon_bits(seg) >= 3.85:
            return True
    return v3 and any(_random_body_token_v3(s) for s in _SEG_SPLIT_RE.split(term) if len(s) >= 12)


# v3 random-token rule (the fixed v1/v2 `H >= 3.85` test can never fire below 15 chars: log2(14) =
# 3.807), so v3 ADDS this rule and keeps that one (it alone catches long letter-only random runs such
# as `qawesirutyopldfghjcvbnzm`). One ASCII alphanumeric segment of >= 12 chars is random-like when
# its entropy is >= 0.80 of the maximum for its length AND either (a) it mixes >= 2 digits with a
# letter majority split into short letter/digit runs (>= 4 runs, mean run length <= 3), or (b) it
# mixes upper and lower case into short camel pieces (>= 5 pieces, mean length <= 2.4). Words and
# snake/camel identifiers stay searchable; the letter-majority clause keeps digit-heavy reference
# numbers that carry vowels (`INV2024A0091E`) searchable (vowel-free ones already fall to the vowel
# rule). Letter-only and symbol-bearing tokens are out of scope here. Case is read from the ORIGINAL
# segment, so a lowercased term is judged by (a) alone.
_LC_RUNS_V3 = re.compile(r"[a-z]+|[0-9]+")
_CAMEL_PIECES_V3 = re.compile(r"[A-Z]+(?![a-z])|[A-Z]?[a-z]+|[0-9]+")


def _random_token_v3(seg: str) -> bool:
    n = len(seg)
    if n < 12 or not (seg.isascii() and seg.isalnum()) or seg.isdigit():
        return False
    low = seg.lower()
    if _shannon_bits(low) < 0.80 * math.log2(n):
        return False
    digits = sum(c.isdigit() for c in low)
    runs = len(_LC_RUNS_V3.findall(low))
    if 2 <= digits < n - digits and runs >= 4 and n <= 3 * runs:
        return True
    if seg != low and seg != seg.upper():  # both cases present
        pieces = len(_CAMEL_PIECES_V3.findall(seg))
        return pieces >= 5 and n <= 2.4 * pieces
    return False


# Text (never paths) is also held to a high-recall rule for generated mixed-case keys: >= 16 ASCII
# alphanumerics, case-sensitive entropy >= 0.80 of the maximum, >= 6 upper / lower / digit runs, a
# lowercase letter, and a run of >= 2 capitals together with a digit or with a second such run.
_CASE_RUNS_V3 = re.compile(r"[A-Z]+|[a-z]+|[0-9]+")


def _random_body_token_v3(seg: str) -> bool:
    """`_random_token_v3`, or a generated mixed-case key: the one rule of index redaction and delivery."""
    if _random_token_v3(seg):
        return True
    n = len(seg)
    if n < 16 or not (seg.isascii() and seg.isalnum()) or seg == seg.upper():
        return False
    runs = _CASE_RUNS_V3.findall(seg)
    capitals = sum(len(r) >= 2 and r.isupper() for r in runs)
    return (len(runs) >= 6 and (capitals >= 2 or capitals == 1 and any(r.isdigit() for r in runs))
            and _shannon_bits(seg) >= 0.80 * math.log2(n))


# The 14-character stamp a typesetting system prints in the margin of every page (`DSKJLZT7X2PROD`): it
# is vowel-poor and looks random, but only names a workstation. It passes only where it stands alone:
# not joined to anything, and not as the value of a `name:` or `name =`.
_STAMP_RE_V3 = re.compile(r"(?=[0-9A-Z]{14}(?![0-9A-Za-z]))(?=[0-9A-F]*[G-Z])[A-Z]+[0-9][A-Z]+[0-9][A-Z]+")
_JOINED_AFTER_RE_V3 = re.compile(r"[=+]|[._\-:,/]*[A-Za-z0-9_]")


def _is_bare_stamp_v3(text: str, start: int, end: int) -> bool:
    if _STAMP_RE_V3.fullmatch(text[start:end]) is None or _JOINED_AFTER_RE_V3.match(text, end):
        return False
    if start and (text[start - 1].isalnum() or text[start - 1] in "._-:,/=+"):
        return False
    while start and (text[start - 1].isspace() or text[start - 1] in "\"'"):
        start -= 1
    return start == 0 or text[start - 1] not in "=:"


def _strip_alnum_suffix(s: str) -> str:
    """`s` minus its trailing letter-led `[a-z][a-z0-9]*` suffix (the LEFTMOST letter of the maximal
    trailing `[a-z0-9]` run starts it), in strictly linear time (a regex `[a-z][a-z0-9]*$` retries
    from every letter of a long run: quadratic)."""
    i = len(s)
    while i > 0 and ("a" <= s[i - 1] <= "z" or "0" <= s[i - 1] <= "9"):
        i -= 1
    for j in range(i, len(s)):
        if "a" <= s[j] <= "z":
            return s[:j]
    return s


def _numeric_secret_v2(low: str) -> bool:
    """v2 card rule on a lowercased term: all-digit segments (after an optional leading `v` and the
    trailing letter-led suffix) summing to >= 12 digits, except IPv4 / ISO date-time shapes."""
    body = _strip_alnum_suffix(low[1:] if (low.startswith("v") and len(low) > 1 and low[1].isdigit()) else low)
    num_segs = [s for s in _SEG_SPLIT_RE.split(body) if s]
    if not (num_segs and all(s.isdigit() for s in num_segs) and sum(len(s) for s in num_segs) >= 12):
        return False
    return not (_IPV4_RE.fullmatch(low) or _ISO_TS_RE.fullmatch(low))


# v3 numbers. `,` and `.` separate the fields of a table row and the parts of a decimal, so digits are
# never added up across them. Only an explicit card is found across any connector: digit groups shaped
# 4-4-4-4, 4-4-4-4-3 or 4-6-5 with a card IIN and a valid Luhn sum. A row of decimals (`4512.1111,1111.10`)
# is none, nor is a window that is not joined by `.` but begins or ends inside a decimal.
# In any other grouping (`4111/11.11.11/1111-1118`) a card needs two kinds of separators, and `,` is none of them, as it
# ends a field: it is a whole run of digit groups, or begins at a group of four. An IPv4 address with a port is none.
_CARD_SEP_V3 = r"(?:[ \t]++|[._\-:,/]++)"
_CARD_RE_V3 = re.compile(
    r"(?<![0-9])(?=((?P<four>[2-6][0-9]{3}(?:S[0-9]{4}){3})(?:S[0-9]{3})?(?![0-9])|[2-6][0-9]{3}S[0-9]{6}S[0-9]{5}(?![0-9])))"
    .replace("S", _CARD_SEP_V3)
)
_MIXED_RUN_RE_V3 = re.compile(r"[0-9]++(?:[._\-:/]++[0-9]++)+")
_ENDPOINT_RE_V3 = re.compile(_IPV4_RE.pattern + r"(?::[0-9]{2,5}|/[0-9]{1,2})")
_FIELD_SPLIT_RE_V3 = re.compile(r"[,.]+")
_DECIMAL_ROW_RE_V3 = re.compile(r"(?=[^.]*\.)[0-9]+(?:\.[0-9]+)?(?:[, \t]+[0-9]+(?:\.[0-9]+)?)+")
_PLAIN_FIELD_RE_V3 = re.compile(r"[0-9\-:/]{1,11}(?:\.[0-9]+)?")  # a date, a time or a number that is never a secret
_DECIMAL_RE_V3 = re.compile(r"(?<![0-9a-z_.])([0-9]++)\.[0-9]++(?![a-z_]|\.[0-9])", re.ASCII | re.IGNORECASE)


# Eight digits of a card, in one group or two of four, and the other eight as a date, whatever joins them. A tab parts two
# fields, and so does a space after a decimal (`4512.3301 1990-01-02`).
_DATED_CARD_RE_V3 = re.compile(
    r"(?<![0-9])(?<![0-9]\.)(?![0-9]{4}\.[0-9]{4} )[2-6][0-9]{3}(?: |[._\-:/]+)?[0-9]{4}(?: |[._\-:/]+)"
    r"(?:19|20)[0-9]{2}-(?:0[1-9]|1[0-2])-(?:0[1-9]|[12][0-9]|3[01])(?![0-9])")
_SPACED_GROUPS_RE_V3 = re.compile(r"(?<![A-Za-z0-9_])[0-9]+(?:[ -][0-9]+)*(?![A-Za-z0-9_])")


def _spaced_card_spans_v3(text: str, least: int = 13, most: int = 19) -> list[tuple[int, int]]:
    """Valid card numbers of `least` to `most` digits, in groups of any size with one space or hyphen between them."""
    spans = []
    for match in _SPACED_GROUPS_RE_V3.finditer(text):
        start, end = match.span()
        if end - start < least:
            continue
        groups = [m.span() for m in _DIGITS_RE.finditer(text, start, end)]
        # A decimal excludes its own integer or fraction group, not a separate numeric run beside it.
        if start >= 2 and text[start - 1] == "." and text[start - 2].isdigit():
            groups = groups[1:]
        if end + 1 < len(text) and text[end] == "." and text[end + 1].isdigit():
            groups = groups[:-1]
        # At most `most` digits are accumulated from each starting group: linear in the run length.
        for first, (a, _) in enumerate(groups):
            digits = ""
            for c, d in groups[first:first + most]:
                if len(digits) + d - c > most:
                    break
                digits += text[c:d]
                if len(digits) >= least and _PATH_IIN_RE.match(digits) and _luhn_ok(digits):
                    spans.append((a, d))
    return spans


def _mixed_card_spans_v3(text: str) -> list[tuple[int, int]]:
    """Valid card numbers of 13..19 digits in any grouping, joined by at least two kinds of separators. At most 19
    digits are read from each group, so this is linear in a run."""
    spans = []
    for run in _MIXED_RUN_RE_V3.finditer(text):
        if run.end() - run.start() < 15 or _ENDPOINT_RE_V3.fullmatch(run[0]):
            continue
        groups = [m.span() for m in _DIGITS_RE.finditer(text, *run.span())]
        for i, (start, first_end) in enumerate(groups):
            four = first_end - start == 4
            if i and not four:
                continue
            digits, seps, end = "", set(), 0
            for j in range(i, len(groups)):
                a, b = groups[j]
                if len(digits) + b - a > 19:
                    break
                if j > i:
                    seps.update(text[groups[j - 1][1]:a])
                digits += text[a:b]
                if (len(digits) >= 13 and len(seps) > 1 and (four or j == len(groups) - 1) and _PATH_IIN_RE.match(digits)
                        and (digits[0] != "2" or len(digits) == 16) and _luhn_ok(digits)):  # `22:34:56.123456789` is a time
                    end = b
            if end:
                spans.append((start, end))
    return spans


def _card_spans_v3(text: str) -> list[tuple[int, int]]:
    """Every explicitly grouped, valid card number in `text`, in order of its beginning."""
    if len(text) < 15:  # 13 digits and two separators
        return []
    spans = _mixed_card_spans_v3(text)
    for m in _DATED_CARD_RE_V3.finditer(text):
        digits = "".join(_DIGITS_RE.findall(m[0]))
        if _PATH_IIN_RE.match(digits) and _luhn_ok(digits):
            spans.append(m.span())
    for m in _CARD_RE_V3.finditer(text):
        for part in (1, "four"):
            a, b = m.span(part)
            if a < 0:
                continue
            card, digits = text[a:b], "".join(_DIGITS_RE.findall(text[a:b]))
            if "." in card:
                if _DECIMAL_ROW_RE_V3.fullmatch(card):
                    continue
            elif a > 1 and text[a - 1] == "." and text[a - 2].isdigit() or text[b:b + 1] == "." and text[b + 1:b + 2].isdigit():
                continue
            if _PATH_IIN_RE.match(digits) and _luhn_ok(digits):
                spans.append((a, b))
                break
    return sorted(spans)


def _numeric_secret_v3(low: str) -> bool:
    """The v2 card rule, but for each `,` / `.` field by itself, and never for the fraction of a decimal;
    or an explicit card (`_card_spans_v3`)."""
    if _card_spans_v3(low):
        return True
    low = _DECIMAL_RE_V3.sub(r"\1", low)
    return all(s.isdigit() for s in _SEG_SPLIT_RE.split(_strip_alnum_suffix(low.removeprefix("v"))) if s) and any(
        _numeric_secret_v2(field) for field in _FIELD_SPLIT_RE_V3.split(low))


def _scrub_num_subruns_v2(text: str) -> str:
    return _NUM_SUBRUN_RE.sub(lambda sm: "" if is_secret_like(sm.group(0), version=2) else sm.group(0), text)


def _scrub_run_v2(run: str) -> str:
    """v2 pass 1 over one maximal connector-joined run: keep a calendar version or ISO date-time
    whole; drop a card-like numeric run whole; in a `/` path drop only the secret-like components;
    drop any other secret-like run whole; then drop the secret-like numeric sub-runs of what is left
    (sub-runs may span `/`, so grouped digits across path components never leak), never cutting into
    an embedded ISO date-time."""
    if _DATE_VER_RE.fullmatch(run) or _ISO_TS_RE.fullmatch(run):
        return run
    if "/" in run and not _numeric_secret_v2(_ISO_TS_EMBED_RE.sub("/", run.lower())):
        parts = run.split("/")
        run = "/".join("" if p and is_secret_like(p, version=2) else p for p in parts)
    if is_secret_like(run, version=2):
        return ""
    out, pos = [], 0
    for tm in _ISO_TS_EMBED_RE.finditer(run):
        out.append(_scrub_num_subruns_v2(run[pos:tm.start()]))
        out.append(tm.group(0))
        pos = tm.end()
    out.append(_scrub_num_subruns_v2(run[pos:]))
    return "".join(out)


# v3 custody redaction is POSITION-PRESERVING: every pass overwrites a dropped span in place with
# `_FILL` (a non-word, non-space, non-connector char: later passes see a hard separator, so dropped
# spans never fuse their neighbours), except dropped `/` path components, which are overwritten with
# `/` (exactly the connectivity the v2 `"/".join` keeps). Every changed char is then blanked to a
# space. The multi-line passes (PEM blocks, wrapped assignments, wrapped cards) fill with
# `_fill_keep_nl_str`, and `\n` is never in the final mask, so line coordinates never move.
_FILL = "\x00"
_NOT_NL_RE = re.compile(r"[^\n]+")
# A maximal run of space/tab-separated digit groups (greedy with no lookaround: linear, maximal).
_SPACED_NUM_RUN_RE_V3 = re.compile(r"[0-9]+(?:[ \t]+[0-9]+)*")
# v3 pass 0a: PEM private-key blocks. A BEGIN header closed by an END footer (before any further
# BEGIN) is dropped through the footer; an unclosed header drops itself plus the line-structured
# payload after it: lines (real or JSON-escaped `\n`) of indent + base64 chunks separated by the
# horizontal whitespace decoders skip, an RFC 1421 header (`Proc-Type:` / `DEK-Info:`), or blank
# (`_scan_pem_body_v3`: one forward pass, no backtracking). Headers are located once.
# A space in a header / footer may be JSON-escaped (` `, hex case-insensitive). The label
# loop is possessive and each atom first rejects the closing `PRIVATE KEY-----` (fixed-width
# lookahead), so the loop never eats `PRIVATE` and no match backtracks.
_PEM_SP_V3 = r"(?: |\\[uU]0020)"
_PEM_TAIL_V3 = r"PRIVATE" + _PEM_SP_V3 + r"KEY-----"
_PEM_LABEL_V3 = _PEM_SP_V3 + r"(?:(?!" + _PEM_TAIL_V3 + r")(?:[A-Z0-9]|" + _PEM_SP_V3 + r")){0,64}+" + _PEM_TAIL_V3
_PEM_BEGIN_RE_V3 = re.compile(r"-----BEGIN" + _PEM_LABEL_V3)
_PEM_END_RE_V3 = re.compile(r"-----END" + _PEM_LABEL_V3)
# A payload line ends at a real line break, a JSON-escaped one (a `\n` / `\u000a` LF, optionally
# after a `\r` / `\u000d` CR; hex case-insensitive), or a quote; never at the other JSON escapes a
# serializer emits mid-line (`\t`, `\r`, `\u0009` / ` ` / `\u000d`, `escape_solidus` `\/`,
# `+`), which the payload alphabet accepts. Every alternative is fixed-width and the payload loop
# is possessive.
_PEM_BREAK_RE_V3 = re.compile(r"\n|(?:\\r|\\u000[dD])?(?:\\n|\\u000[aA])")
_PEM_LINE_END_RE_V3 = re.compile(_PEM_BREAK_RE_V3.pattern + r"|[\"']")
_PEM_UWS_V3 = ("0009", "0020", "000d")  # JSON `\uXXXX` horizontal whitespace (hex lower-cased)
_PEM_PAYLOAD_RE_V3 = re.compile(r"(?:[A-Za-z0-9+/= \t\r]|\\[tr/]|\\u[0-9A-Fa-f]{4})*+")
_PEM_HEADERS_V3 = ("Proc-Type", "DEK-Info")
# v3 pass 0: credential assignments. Keys: the v2 `api[_-]?key*` family plus `secret` / `password` /
# `passwd` (optionally `_`/`-` suffixed: `client_secret`, `secret_key`, `password-hash`; never
# `secretary` or `passwords`). Delimiter and value are separated by one bounded `[ \t\r\n]` gap: on
# the same line (aligned `api_key:      v`), or crossing line breaks (`"api_key":\n\n  "v"`, YAML
# `secret:\n  v`), where the value must be whole and must not itself open a mapping
# (`secret:\n  name: x` and `secret:\n  "name": x` are kept). A value is a closed quoted string of
# any length (backslash escapes; spanning at most 16 lines, line breaks kept), an unquoted run of
# any length that cannot start with a quote, or (same line only) an unterminated quote, dropped
# through the end of its line. Every value atom is unambiguous and possessive, so a value that
# fails the wrapped mapping check never backtracks into a shorter match, and a failed attempt
# costs O(the text it scanned).
_ASSIGN_KEY_V3 = (
    r"(?<![A-Za-z0-9])(?:api[_-]?key[A-Za-z0-9_\-]{0,64}|secret(?:[_-][A-Za-z0-9_\-]{0,64})?"
    r"|passw(?:or)?d(?:[_-][A-Za-z0-9_\-]{0,64})?)[\"']?[ \t]{0,4}(?P<d>[=:])"
)
_ASSIGN_QUOTED_V3 = (
    r"\"(?:\\.|[^\"\\\r\n])*+(?:\r?\n(?:\\.|[^\"\\\r\n])*+){0,15}+\""
    r"|'(?:\\.|[^'\\\r\n])*+(?:\r?\n(?:\\.|[^'\\\r\n])*+){0,15}+'"
)
_ASSIGN_UNTERMINATED_V3 = r"[\"'][^\n]*+"
_ASSIGN_UNQUOTED_V3 = r"(?![\"'])[^\s\"',;]++"
_ASSIGN_RE_V3 = re.compile(
    _ASSIGN_KEY_V3 + r"(?:[ \t]{0,256}(?:" + _ASSIGN_QUOTED_V3 + "|" + _ASSIGN_UNTERMINATED_V3
    + "|(?P<su>" + _ASSIGN_UNQUOTED_V3 + r"))"
    r"|[ \t\r]{0,64}\n[ \t\r\n]{0,256}(?:" + _ASSIGN_QUOTED_V3 + "|(?P<wu>" + _ASSIGN_UNQUOTED_V3
    + r")(?<!:))(?![ \t]*+[:=]))",
    re.IGNORECASE,
)
# A LINE-LEADING YAML key (only indent and an optional quote before it on its line, `:` delimiter;
# `=` keys keep one token, so `api_key = v trailing prose` stays searchable) with an UNQUOTED
# value (`su` same line, `wu` wrapped onto a more-indented line) owns the whole plain scalar: the
# rest of the value line up to the line end, stopping early only at a `,` / `;` whose following
# segment (up to the next `,` / `;` / line end) opens a mapping (`api_key: tok, owner: ops` stays
# split; `password: blue, orchard` does not), and when that reaches the line end, every
# YAML-folded continuation line indented deeper than the key that is non-blank and not a comment,
# under the same segment rule (`_line_scalar_end_v3`): a line whose first segment opens a mapping
# ends the scalar before it; one with a later mapping segment ends it at that `,` / `;`.
_ASSIGN_LINE_REST_V3 = re.compile(r"[^,;\r\n]*+")
_ASSIGN_EQ_MAPPING_V3 = re.compile(r"[^\s=]++[ \t]*+=[ \t]")


def _opens_mapping_v3(content: str) -> bool:
    """`content` (one line, indent stripped) opens a mapping: a `:` followed by whitespace or the
    line end, a quoted key (`"name":x`), or a leading `key = v`. Linear: `find` scans only forward."""
    c = content.find(":")
    while c >= 0:
        if c + 1 == len(content) or content[c + 1] in " \t\r" or (c and content[c - 1] in "\"'"):
            return True
        c = content.find(":", c + 1)
    return _ASSIGN_EQ_MAPPING_V3.match(content) is not None


def _line_indent_v3(text: str, pos: int) -> int | None:
    """Indent width of the line holding `pos` if only `[ \\t]` precede `pos` on it, else None."""
    i = pos
    while i > 0 and text[i - 1] in " \t":
        i -= 1
    return pos - i if i == 0 or text[i - 1] == "\n" else None


def _line_scalar_end_v3(text: str, pos: int, first: bool = True) -> tuple[int, bool]:
    """Scan the `,` / `;` segments of the line from `pos`, each once (linear in the line). Returns
    `(pos, True)` if the first segment opens a mapping (checked only when `first`), `(i, True)` for
    the `,` / `;` at `i` before the first later segment that does, else `(end of the scan, False)`."""
    n = len(text)
    e = _ASSIGN_LINE_REST_V3.match(text, pos).end()
    if first and _opens_mapping_v3(text[pos:e].lstrip(" \t")):
        return pos, True
    while e < n and text[e] in ",;":
        s = _ASSIGN_LINE_REST_V3.match(text, e + 1).end()
        if _opens_mapping_v3(text[e + 1:s].lstrip(" \t")):
            return e, True
        e = s
    return e, False


def _plain_scalar_end_v3(text: str, pos: int, key_indent: int) -> int:
    """End of the unquoted plain scalar whose value text continues at `pos` (see `_ASSIGN_LINE_REST_V3`)."""
    n = len(text)
    e, hit = _line_scalar_end_v3(text, pos, first=False)
    if hit:
        return e
    while True:
        if text.startswith("\r\n", e):
            ls = e + 2
        elif text.startswith("\n", e):
            ls = e + 1
        else:
            break
        le = text.find("\n", ls)
        le = n if le < 0 else le
        cs = ls
        while cs < le and text[cs] in " \t":
            cs += 1
        content = text[cs:le].rstrip("\r")
        if cs - ls <= key_indent or not content or content[0] == "#":
            break
        seg, hit = _line_scalar_end_v3(text, cs)  # the same segment rule as the value line
        if hit:
            return e if seg == cs else seg
        e = le
    return e


def _scrub_assignments_v3(text: str) -> str:
    """v3 pass 0 (see `_ASSIGN_RE_V3`): every match is dropped (line breaks kept); a line-leading
    unquoted value is widened to its whole plain scalar. The scan resumes strictly past each
    (widened) span, so no text is scanned twice and the pass is linear."""
    spans: list[tuple[int, int]] = []
    pos = 0
    while (m := _ASSIGN_RE_V3.search(text, pos)) is not None:
        end = m.end()
        val = "su" if m.start("su") >= 0 else "wu" if m.start("wu") >= 0 else None
        if val is not None and m.group("d") == ":" and m.group(val)[0] not in "{[":
            ks = m.start() - (m.start() > 0 and text[m.start() - 1] in "\"'")
            key_indent = _line_indent_v3(text, ks)
            if key_indent is not None:
                if val == "su":
                    end = _plain_scalar_end_v3(text, end, key_indent)
                else:
                    vs = m.start("wu")
                    v_indent = _line_indent_v3(text, vs)
                    if v_indent is not None and v_indent > key_indent and _line_scalar_end_v3(text, vs) != (vs, True):
                        end = _plain_scalar_end_v3(text, end, key_indent)
        spans.append((m.start(), end))
        pos = end
    if not spans:
        return text
    out, pos = [], 0
    for a, b in spans:
        out.append(text[pos:a])
        out.append(_fill_keep_nl_str(text[a:b]))
        pos = b
    out.append(text[pos:])
    return "".join(out)
# v3 pass 0c: digit runs whose separators mix `-` with spaces or wrap ONE line (`4111-1111 1111-1111`,
# `4111 1111\n1111 1111`). Pure space/tab runs keep the exact pass-0b rule above.
_NUM_RUN_RE_V3 = re.compile(r"[0-9]+(?:(?:[ \t\-]+(?:\r?\n[ \t]*)?|\r?\n[ \t]*)[0-9]+)*")
_DIGITS_RE = re.compile(r"[0-9]+")


def _fill(m: re.Match[str]) -> str:
    return _FILL * (m.end() - m.start())


def _fill_keep_nl_str(s: str) -> str:
    return _NOT_NL_RE.sub(lambda m: _FILL * len(m.group(0)), s)




def _skip_pem_ws_v3(text: str, pos: int, end: int) -> int:
    """First index in `[pos, end)` past horizontal whitespace, raw (`[ \\t\\r]`) or JSON-escaped
    (`\\\\t` / `\\\\r` / `\\\\u0009` / `\\\\u0020` / `\\\\u000d`, but never the CR escape that opens
    an escaped CRLF line break, `_PEM_BREAK_RE_V3`)."""
    while pos < end:
        if text[pos] in " \t\r":
            pos += 1
        elif text[pos] != "\\" or _PEM_BREAK_RE_V3.match(text, pos) is not None:
            break
        elif pos + 1 < end and text[pos + 1] in "tr":
            pos += 2
        elif pos + 6 <= end and text[pos + 1] == "u" and text[pos + 2:pos + 6].lower() in _PEM_UWS_V3:
            pos += 6
        else:
            break
    return pos


def _strip_pem_ws_v3(line: str) -> str:
    """`line` without leading/trailing raw or JSON-escaped horizontal whitespace (linear)."""
    a = _skip_pem_ws_v3(line, 0, len(line))
    b = len(line)
    while b > a:
        if line[b - 1] in " \t\r":
            b -= 1
        elif b - 2 >= a and line[b - 2] == "\\" and line[b - 1] in "tr":
            b -= 2
        elif b - 6 >= a and line.startswith("\\u", b - 6) and line[b - 4:b].lower() in _PEM_UWS_V3:
            b -= 6
        else:
            break
    return line[a:b]


def _scan_pem_body_v3(text: str, start: int) -> int:
    """End of the unclosed PEM payload after the BEGIN header ending at `start`.

    Single forward pass, cursor strictly monotone, every char visited O(1) times: trailing raw or
    JSON-escaped horizontal whitespace, then while a line break follows (`_PEM_BREAK_RE_V3`: literal
    `\\n`, or a JSON-escaped LF optionally after an escaped CR), take the line up to the next line end
    (`_PEM_LINE_END_RE_V3`) and accept it iff, stripped of that whitespace, it is blank, an RFC 1421
    header, or base64 chunks separated by spaces/tabs, JSON-escaped `\\\\t` / `\\\\r` / `\\\\/` or
    `\\\\uXXXX` allowed (a non-header line is cut at its first `,`, which ends the payload). Stop at
    the first rejected line."""
    n = len(text)
    pos = _skip_pem_ws_v3(text, start, n)
    stop = pos
    while True:
        bm = _PEM_BREAK_RE_V3.match(text, pos)
        if bm is None:
            return stop
        ls = bm.end()
        em = _PEM_LINE_END_RE_V3.search(text, ls)
        le = em.start() if em is not None else n
        line = _strip_pem_ws_v3(text[ls:le])
        last = False
        if line.startswith(_PEM_HEADERS_V3):
            kw = _PEM_HEADERS_V3[0] if line.startswith(_PEM_HEADERS_V3[0]) else _PEM_HEADERS_V3[1]
            ok = _strip_pem_ws_v3(line[len(kw):]).startswith(":")
        else:
            ok = False
        if not ok:
            comma = text.find(",", ls, le)
            if comma >= 0:
                le, last = comma, True
                line = _strip_pem_ws_v3(text[ls:le])
            ok = _PEM_PAYLOAD_RE_V3.fullmatch(line) is not None
        if not ok:
            return stop
        stop = pos = le
        if last:
            return stop


def _scrub_pem_v3(text: str) -> str:
    """v3 pass 0a (see `_PEM_BEGIN_RE_V3`)."""
    if "KEY-----" not in text:  # also covers a JSON-escaped `PRIVATE KEY-----`
        return text
    end_spans = [(em.start(), em.end()) for em in _PEM_END_RE_V3.finditer(text)]
    end_i = 0  # monotone cursor: BEGIN matches only move forward
    out, pos = [], 0
    m = _PEM_BEGIN_RE_V3.search(text)
    while m is not None:
        nxt = _PEM_BEGIN_RE_V3.search(text, m.end())
        while end_i < len(end_spans) and end_spans[end_i][0] < m.end():
            end_i += 1
        if end_i < len(end_spans) and (nxt is None or end_spans[end_i][0] < nxt.start()):
            stop = end_spans[end_i][1]
        else:
            stop = _scan_pem_body_v3(text, m.end())
        out.append(text[pos:m.start()])
        out.append(_fill_keep_nl_str(text[m.start():stop]))
        pos = stop
        m = nxt if nxt is None or nxt.start() >= stop else _PEM_BEGIN_RE_V3.search(text, stop)
    out.append(text[pos:])
    return "".join(out)


def _luhn_ok(digits: str) -> bool:
    total = 0
    for i, c in enumerate(reversed(digits)):
        d = ord(c) - 48
        if i % 2:
            d = d * 2 - 9 if d > 4 else d * 2
        total += d
    return total % 10 == 0


def _scrub_wrapped_pan_v3(m: re.Match[str]) -> str:
    """v3 pass 0c over one digit run joined by `-` and/or single line breaks: a window of
    consecutive groups shaped 4-4-4-4 or 4-6-5, not all calendar years, spanning at most one line
    break (and then also Luhn-valid, so a two-column table of 4-digit numbers stays searchable) is a
    card; every line piece of the run it touches is dropped whole (`\n` kept)."""
    run = m.group(0)
    if "-" not in run and "\n" not in run:
        return run  # pure space/tab run: pass 0b already decided it
    groups = [(g.start(), g.end()) for g in _DIGITS_RE.finditer(run)]
    lines, ln = [], 0
    for k, (a, _b) in enumerate(groups):
        if k and "\n" in run[groups[k - 1][1]:a]:
            ln += 1
        lines.append(ln)
    lens = [b - a for a, b in groups]
    hit: set[int] = set()
    for i in range(len(groups)):
        if lens[i] != 4:
            continue
        for shape in ((4, 4, 4, 4), (4, 6, 5)):
            j = i + len(shape)
            if tuple(lens[i:j]) != shape:
                continue
            gs = [run[a:b] for a, b in groups[i:j]]
            if all(len(g) == 4 and 1900 <= int(g) <= 2099 for g in gs):
                continue
            span = lines[j - 1] - lines[i]
            if span == 0 and "-" not in run[groups[i][1]:groups[j - 1][0]]:
                continue  # same-line space/tab window: pass 0b already decided it
            if span == 0 or (span == 1 and _luhn_ok("".join(gs))):
                hit.update(lines[i:j])
    if not hit:
        return run
    first = {}
    last = {}
    for k, line in enumerate(lines):
        first.setdefault(line, groups[k][0])
        last[line] = groups[k][1]
    chars = list(run)
    for line in hit:
        for p in range(first[line], last[line]):
            if chars[p] != "\n":
                chars[p] = _FILL
    return "".join(chars)


def _is_year_run_v3(run: str) -> bool:
    """Every space/tab-separated group is a 4-digit calendar year in 1900..2099."""
    return all(len(g) == 4 and 1900 <= int(g) <= 2099 for g in run.split())


def _has_luhn_card_v3(groups: list[str]) -> bool:
    """Some window of consecutive groups is shaped 4-4-4-4 or 4-6-5, not all calendar years, and
    Luhn-valid."""
    lens = [len(g) for g in groups]
    for i in range(len(groups)):
        for shape in ((4, 4, 4, 4), (4, 6, 5)):
            gs = groups[i:i + len(shape)]
            if (tuple(lens[i:i + len(shape)]) == shape and not _is_year_run_v3(" ".join(gs))
                    and _luhn_ok("".join(gs))):
                return True
    return False


def _scrub_spaced_pan_v3(m: re.Match[str]) -> str:
    """v3 pass 0b over one maximal run of digit groups separated by spaces or tabs: a run with a valid
    card (`_card_spans_v3`) is dropped WHOLE, so no tail group is stranded; any other is a table row."""
    return _fill(m) if _card_spans_v3(m.group(0)) else m.group(0)


def _scrub_grouped_pans_v3(text: str) -> str:
    """v3 pass 0d: valid cards grouped by any connector, also across the fields of a row, and those of 16 digits in groups
    of any size by spaces or hyphens (`41234567 1990-01-02`)."""
    out, pos = [], 0
    for a, b in sorted([*_card_spans_v3(text), *_spaced_card_spans_v3(text, 16, 16)]):
        out += [text[pos:a], _FILL * (b - max(a, pos))]
        pos = max(pos, b)
    return "".join((*out, text[pos:]))


def _scrub_num_subruns_v3(text: str) -> str:
    return _NUM_SUBRUN_RE.sub(lambda sm: _fill(sm) if is_secret_like(sm.group(0), version=3) else sm.group(0), text)


def _scrub_run_v3(run: str) -> str:
    """`_scrub_run_v2` under v3 rules, same length as `run` (see `_FILL`), each `,` field by itself."""
    if _PLAIN_FIELD_RE_V3.fullmatch(run) or _DATE_VER_RE.fullmatch(run) or _ISO_TS_RE.fullmatch(run):
        return run
    if "," in run:
        return ",".join(_scrub_run_v3(field) if field else field for field in run.split(","))
    if "/" in run and not _numeric_secret_v3(_ISO_TS_EMBED_RE.sub("/", run.lower())):
        run = "/".join("/" * len(p) if p and (is_secret_like(p, version=3) or _STAMP_RE_V3.fullmatch(p)) else p for p in run.split("/"))
    if is_secret_like(run, version=3):
        return _FILL * len(run)
    out, pos = [], 0
    for tm in _ISO_TS_EMBED_RE.finditer(run):
        out.append(_scrub_num_subruns_v3(run[pos:tm.start()]))
        out.append(tm.group(0))
        pos = tm.end()
    out.append(_scrub_num_subruns_v3(run[pos:]))
    return "".join(out)


_JUDGED_TOKENS_V3 = 1 << 16  # tokens of one text that are looked at together, and of which the judgment is kept while it is read
# Without 12 digits that only these characters part, no rule finds a card number: each reads 13 or more, over no other character.
_CARD_DIGITS_RE_V3 = re.compile(r"[0-9](?:[ \t\r\n._\-:,/]*+[0-9]){11}")
_PREFIXES_V3 = ("sk_", "sk-", "pk_", "pk-", "rk_", "rk-", "ghp_", "gho_", "ghs_", "xoxb_", "xoxp_", "akia", "apikey", "api_key", "api-key")


def _fill_judged(rule: re.Pattern[str], text: str, judge: Callable[[str], bool], fill: Callable[[re.Match[str]], str] = _fill) -> str:
    """`text` with `fill` in place of every match of `rule` that `judge` finds something in. `judge` is asked once for all equal
    matches among many, as it goes by nothing but their text; `fill` may still look at where one stands."""
    found, every, whole = set(), rule.finditer(text), operator.itemgetter(0)
    while some := set(map(whole, itertools.islice(every, _JUDGED_TOKENS_V3))):
        found.update(filter(judge, some))
    out, pos = [], 0
    for m in rule.finditer(text) if found else ():
        if m[0] in found:
            out += [text[pos:m.start()], fill(m)]
            pos = m.end()
    return "".join((*out, text[pos:])) if out else text


def _utf32(text: str) -> np.ndarray:
    return np.frombuffer(text.encode("utf-32-le", "surrogatepass"), dtype=np.uint32)


def _redaction_char_mask_v3(text: str) -> np.ndarray:
    """Bool mask over the chars of `text` that v3 custody drops (never a `\n`). EMPTY when no pass
    changed anything: a clean text allocates no UTF-32 copy. What a run or span is judged to be depends on nothing but
    itself, so those met lately are not judged again."""
    scrub_run = functools.lru_cache(_JUDGED_TOKENS_V3)(_scrub_run_v3)
    is_secret = functools.lru_cache(_JUDGED_TOKENS_V3)(functools.partial(is_secret_like, version=TOKENIZER_VERSION_V3))
    out = _scrub_pem_v3(text)
    out = _scrub_assignments_v3(out)
    if _CARD_DIGITS_RE_V3.search(out):
        out = _SPACED_NUM_RUN_RE_V3.sub(_scrub_spaced_pan_v3, out)
        out = _NUM_RUN_RE_V3.sub(_scrub_wrapped_pan_v3, out)
        out = _scrub_grouped_pans_v3(out)
    out = _fill_judged(_RUN_RE, out, lambda run: _STAMP_RE_V3.fullmatch(run) is not None or scrub_run(run) != run,
                       lambda m: _fill(m) if _STAMP_RE_V3.fullmatch(m[0]) and not _is_bare_stamp_v3(m.string, *m.span()) else scrub_run(m[0]))
    if not out.isascii() or any(map(out.lower().__contains__, _PREFIXES_V3)):  # else the rule, which ignores case, has no match
        out = _fill_judged(_PREFIX_SPAN_RE_V2, out, is_secret)
    out = _fill_judged(_WIDE_SPAN_RE_V2, out, lambda span: is_secret(span.strip(".,:/+-")))
    if out == text:
        return np.zeros(0, dtype=bool)
    orig = _utf32(text)
    return (orig != _utf32(out)) & (orig != 10)


def redact_text_v3(text: str) -> str:
    """v3 custody redaction of one text: every dropped char becomes a space (same length, same
    lines, no fused words). Used for queries, path prefixes and `scrub_secret_spans(version=3)`."""
    mask = _redaction_char_mask_v3(text)
    if not mask.any():
        return text
    return np.where(mask, np.uint32(32), _utf32(text)).astype("<u4").tobytes().decode("utf-32-le", "surrogatepass")


def redact_source_bytes_v3(raw: bytes) -> tuple[bytes, tuple[tuple[int, int], ...]]:
    """Whole-source v3 redaction over raw bytes: `(redacted, intervals)`.

    The source is decoded ONCE (`surrogateescape`: each invalid byte is exactly one char), so every
    char maps to its exact UTF-8 byte width and the char mask lifts to a byte mask 1-to-1. Every byte
    of a dropped char becomes `b" "` (`\n` is never dropped), so `len(redacted) == len(raw)`, every
    byte offset and line boundary is preserved, and `redacted[a:b]` is the sanitized view of the raw
    span `[a, b)`. `intervals` are the coalesced, sorted dropped byte ranges `[a, b)`. Secrets that
    straddle any later chunk boundary are found because the whole source is scanned."""
    text = raw.decode("utf-8", "surrogateescape")
    mask = _redaction_char_mask_v3(text)
    if not mask.any():
        return bytes(raw), ()
    if len(text) != len(raw):
        cp = _utf32(text)
        width = 1 + (cp >= 0x80).astype(np.int64) + (cp >= 0x800) + (cp >= 0x10000)
        width[(cp >= 0xDC80) & (cp <= 0xDCFF)] = 1  # surrogateescape: one invalid raw byte
        mask = np.repeat(mask, width)
    if mask.size != len(raw):
        raise AssertionError("v3 redaction byte map does not cover the source 1-to-1")
    buf = np.frombuffer(raw, dtype=np.uint8).copy()
    mask &= buf != 10
    buf[mask] = 32
    edge = np.zeros(1, dtype=np.int8)  # int8 sentinels: the boundary diff never promotes to int64
    edges = np.flatnonzero(np.diff(np.concatenate((edge, mask.view(np.int8), edge))))
    intervals = tuple((int(a), int(b)) for a, b in zip(edges[0::2], edges[1::2]))
    return buf.tobytes(), intervals


# v3 PATH custody (source_ids). The body rules misfire on file names (accession numbers, timestamps,
# ticket ids, git SHAs and UUIDs are not credentials), so a path is judged per component (split on
# `/` and `\`), plus ONE whole-path credential-assignment pass (`_PATH_ASSIGN_TAIL_RE_V3`, below).
# A component is withheld WHOLE (blanked to spaces, same length) only when it carries
# an explicit credential shape: the v2 prefix matcher, the provider shapes below (path-only, so body
# redaction is unchanged), a credential assignment, a PEM header, a 4-4-4-4 / 4-6-5 digit run joined
# by `-` / `_` / `.` / spaces that is not all calendar years nor led by a `YYYY` + `MMDD` stamp, a
# compact 13..19-digit card (`_path_compact_pan_v3`), or an ASCII alphanumeric sub-token (split on
# every other char) that is v3-random (`_random_token_v3`) and not 8..40 pure hex. Other digit-only
# runs (dates, accession / ticket / timestamp ids), pure hex (SHAs, content hashes, UUID groups) and
# ordinary names never withhold a path. `is_secret_path_v3(p) == (redact_path_v3(p) != p)` by construction.
_PATH_PARTS_RE = re.compile(r"([/\\])")
_PATH_CRED_RE_V3 = re.compile(
    r"(?<![A-Za-z0-9])(?:github_pat_[A-Za-z0-9_]{10}|xox[abprs]-[A-Za-z0-9\-]{6}|AIza[0-9A-Za-z_\-]{20}"
    r"|glpat-[0-9A-Za-z_\-]{10}|ASIA[0-9A-Z]{12}|eyJ[A-Za-z0-9_\-]{8,4096}+\.[A-Za-z0-9_\-]{8})"
)
_PATH_ASSIGN_RE_V3 = re.compile(
    r"(?<![A-Za-z0-9])(?:api[_-]?key[A-Za-z0-9_\-]{0,64}|(?:secret|passw(?:or)?d|token)(?:[_-][A-Za-z0-9_\-]{0,64})?)"
    r"[\"']?[ \t]{0,4}[=:][ \t]{0,4}[^\s=:]",
    re.IGNORECASE,
)
# Whole-path assignment pass (fails closed): a credential key, then any run (unbounded, possessive)
# of whitespace (Unicode included) or quotes within the same component, then `=` / `:`. No value is
# required: in a path the value's extent is ambiguous. It may be padded past any fixed gap
# (`password=        v`, a superset of the body rule's same-line `[ \t]{0,256}`), empty, or
# continue across `/` / `\` (`password=/secret/val`, base64 `api_key=abc/def`). Path separators are
# NOT matched before `=` / `:`, so benign paths like `docs/token/=guide.md` stay visible. On a hit
# the key's component and EVERY later component are blanked. Every `_PATH_ASSIGN_RE_V3` match is
# also a match here, so the rule only ever ADDS withheld paths and blanked chars to what the
# 76f48499 v3 writer withheld: upgrading a reader never exposes a source_id an earlier writer withheld.
_PATH_ASSIGN_TAIL_RE_V3 = re.compile(
    r"(?<![A-Za-z0-9])(?:api[_-]?key[A-Za-z0-9_\-]{0,64}|(?:secret|passw(?:or)?d|token)(?:[_-][A-Za-z0-9_\-]{0,64})?)"
    r"[\s\"']*+[=:]",
    re.IGNORECASE,
)
_PATH_NUM_RUN_RE_V3 = re.compile(r"[0-9]+(?:[ \t\-_.]+[0-9]+)*")
_PATH_DIGITS_RE = re.compile(r"(?<![0-9])[0-9]{13,19}(?![0-9])")
_PATH_IIN_RE = re.compile(r"[3-6]|2(?:22[1-9]|2[3-9][0-9]|[3-6][0-9]{2}|7[01][0-9]|720)")
_PATH_ALNUM_RE = re.compile(r"[A-Za-z0-9]+")
_PATH_HEX_RE = re.compile(r"[0-9A-Fa-f]{8,40}")
_PATH_HEX_FULL_RE = re.compile(r"[0-9A-Fa-f]+")


def _date_led_v3(groups: list[str]) -> bool:
    """The window opens with a `YYYY` (1900..2099) then `MMDD` stamp (`2024_0115_1230_4500`)."""
    return 1900 <= int(groups[0]) <= 2099 and 1 <= int(groups[1][:2]) <= 12 and 1 <= int(groups[1][2:4]) <= 31


def _path_pan_v3(comp: str) -> bool:
    """`comp` holds a 4-4-4-4 / 4-6-5 window of `-` / `_` / `.` / space-joined digit groups that is
    neither all calendar years nor date-led (`YYYY_MM_DD_...` never forms the shape at all)."""
    for m in _PATH_NUM_RUN_RE_V3.finditer(comp):
        groups = _DIGITS_RE.findall(m.group(0))
        lens = tuple(len(g) for g in groups)
        for i in range(len(groups)):
            for shape in ((4, 4, 4, 4), (4, 6, 5)):
                gs = groups[i:i + len(shape)]
                if lens[i:i + len(shape)] == shape and not _is_year_run_v3(" ".join(gs)) and not _date_led_v3(gs):
                    return True
    return False


def _path_compact_pan_v3(comp: str) -> bool:
    """`comp` holds a maximal 13..19-digit run with a card IIN (`3`..`6`, or Mastercard `2221`..`2720`)
    that is Luhn-valid and not inside a lettered hex token (a hash). The IIN rejects a leading `0`
    (`0001373715...`), a `19xx` / `20xx` `YYYYMMDD` stamp and today's `1...` epoch / snowflake ids;
    Luhn rejects 9 in 10 of the rest (`4111111111111112` is not a card number)."""
    for m in _PATH_DIGITS_RE.finditer(comp):
        a, b = m.span()
        while a and comp[a - 1].isascii() and comp[a - 1].isalnum():
            a -= 1
        while b < len(comp) and comp[b].isascii() and comp[b].isalnum():
            b += 1
        tok = comp[a:b]
        if not tok.isdigit() and _PATH_HEX_FULL_RE.fullmatch(tok) is not None:
            continue
        if _PATH_IIN_RE.match(m.group(0)) is not None and _luhn_ok(m.group(0)):
            return True
    return False


def _secret_path_component_v3(comp: str) -> bool:
    if not comp.strip():
        return False
    if (has_secret_prefix_v2(comp) or _PATH_CRED_RE_V3.search(comp) is not None
            or _PATH_ASSIGN_RE_V3.search(comp) is not None or _PEM_BEGIN_RE_V3.search(comp) is not None
            or _path_pan_v3(comp) or _path_compact_pan_v3(comp)):
        return True
    return any(_random_token_v3(t) and _PATH_HEX_RE.fullmatch(t) is None for t in _PATH_ALNUM_RE.findall(comp))


@functools.lru_cache(maxsize=1 << 16)
def redact_path_v3(source_id: str) -> str:
    """v3 path custody redaction (see `_secret_path_component_v3`): every credential-bearing path
    component becomes spaces (same length), as does every component after a credential-assignment key
    (`_PATH_ASSIGN_TAIL_RE_V3`); separators and benign components are kept verbatim.
    The ONE path view v3 ingest encodes and indexes."""
    parts = _PATH_PARTS_RE.split(source_id)  # components at even indices, separators at odd
    hit = [i % 2 == 0 and _secret_path_component_v3(p) for i, p in enumerate(parts)]
    tail = _PATH_ASSIGN_TAIL_RE_V3.search(source_id)
    if tail is not None:  # blank the key's component through the end of the path
        end = 0
        for i, p in enumerate(parts):
            end += len(p)
            if i % 2 == 0 and end > tail.start():
                hit[i::2] = [True] * len(hit[i::2])
                break
    if not any(hit):
        return source_id
    return "".join(" " * len(p) if h else p for p, h in zip(parts, hit))


def is_secret_path_v3(source_id: str) -> bool:
    """A v3 pin withholds `source_id` from every egress exactly when v3 ingest redacted any of it."""
    return redact_path_v3(source_id) != source_id


def tokenize_path(source_id: str, *, version: int = TOKENIZER_VERSION_CURRENT) -> list[str]:
    """Path-field tokens of one source_id. v1/v2: `tokenize_generic` (bit-for-bit). v3: the v2
    grammar over `redact_path_v3`, with no further secret filter (the path rule already blanked every
    credential component, and a visible path egresses verbatim in pointers anyway), and every
    `_`-joined token also emits its `_` pieces, so a filing date joined to an accession number
    (`2024-01-25_0001373715-...`) or a `2024_01_15_123456` stamp keeps `2024` / `01` / `25` searchable."""
    _check_tokenizer_version(version)
    if version < TOKENIZER_VERSION_V3:
        return tokenize_generic(source_id, version=version)
    out: list[str] = []
    for tok in _grammar_tokens(redact_path_v3(source_id), version, judge=False):
        out.append(tok)
        if "_" in tok:
            out.extend(p for p in tok.split("_")
                       if (len(p) >= 2 or (len(p) == 1 and p.isdigit())) and p not in _STOPWORDS_V2)
    return out


def scrub_secret_spans(text: str, *, version: int = TOKENIZER_VERSION_V1) -> str:
    """Remove credential-shaped spans BEFORE tokenization.

    v1: whitespace-delimited spans (punctuation-stripped) that are secret-like are dropped.
    v2: pass 0 drops `api_key = value` assignments and space-grouped card numbers, then three
    passes over the full text — (1) maximal connector-joined runs (secret path components only, in a
    `/` path) and their numeric sub-runs, (2) explicit key-prefix spans, (3) wide `[\\w.,:/+-]` spans.
    v3: the same passes under v3 rules, position-preserving (`redact_text_v3`)."""
    _check_tokenizer_version(version)
    if version == TOKENIZER_VERSION_V3:
        return redact_text_v3(text)
    if version == TOKENIZER_VERSION_V1:
        kept = []
        for raw_tok in text.split():
            cleaned = raw_tok.strip(".,;:!?()[]{}<>\"'`")
            if cleaned and is_secret_like(cleaned, version=1):
                continue
            kept.append(raw_tok)
        return " ".join(kept)
    pass0 = _SPACED_PAN_RE_V2.sub("", _API_KEY_ASSIGN_RE_V2.sub("", text))
    pass1 = _RUN_RE.sub(lambda m: _scrub_run_v2(m.group(0)), pass0)
    pass2 = _PREFIX_SPAN_RE_V2.sub(
        lambda m: "" if is_secret_like(m.group(0), version=2) else m.group(0), pass1,
    )
    return _WIDE_SPAN_RE_V2.sub(
        lambda m: "" if is_secret_like(m.group(0).strip(".,:/+-"), version=2) else m.group(0), pass2,
    )


def _span_tokens_v2(body: str) -> list[str]:
    """Classify one lowercased ASCII span: grouped numeric (commas dropped, ONE canonical token),
    dotted numeric/version, simple word, else the ASCII word runs of a malformed span."""
    if _GROUPED_FULL_V2.fullmatch(body):
        return [body.replace(",", "")]
    if _DOTTED_FULL_V2.fullmatch(body) or _SIMPLE_FULL_V2.fullmatch(body):
        return [body]
    return _FALLBACK_ASCII_V2.findall(body)


def tokenize_generic(text: str, *, version: int = TOKENIZER_VERSION_CURRENT) -> list[str]:
    """Domain-agnostic lexical tokenization.

    v1 (legacy, bit-for-bit): lowercase `[a-z0-9_]+` runs longer than 2 chars minus stopwords.
    v2: v2 custody scrub, span-first extraction before lowercasing (spans mixing a non-ASCII
    letter/digit with an ASCII digit are skipped whole), one canonical token per numeric span, and 2+ char tokens or
    bare 1-digit numerals, minus the v2 stoplist and secret-like tokens.
    v3: the v2 grammar over the v3 custody redaction, judged by the v3 rules (spans keep their case)."""
    _check_tokenizer_version(version)
    if "\x00" in text:  # same index view as `RawUnit.text` (defense in depth; NUL is a separator anyway)
        text = text.replace("\x00", " ")
    if version == TOKENIZER_VERSION_V1:
        return [w for w in _TOKEN_RE_V1.findall(text.lower()) if len(w) > 2 and w not in _STOPWORDS_V1]
    return _grammar_tokens(scrub_secret_spans(text, version=version), version)


def _grammar_tokens(scrubbed: str, version: int, *, judge: bool = True) -> list[str]:
    """The v2/v3 span grammar over already-scrubbed text (`judge=False`: no per-span secret filter)."""
    out: list[str] = []
    # Pieces lying inside a recognized ISO date-time (`03.123456789z`) skip the secret filter: their
    # characters are calendar-constrained, and judged alone they look like random fragments. A span
    # crossing a date-time edge (`03.123456789Z,next`: `[\w.,%]` joins the `,`) is cut at that edge, so
    # the date-time piece and its neighbour are each judged alone. Both lists are position-sorted and
    # disjoint, so one advancing cursor (`ts_idx`) keeps the whole pass linear.
    ts_bounds = [(tm.start(), tm.end()) for tm in _ISO_TS_EMBED_RE.finditer(scrubbed)]
    ts_idx, n_ts = 0, len(ts_bounds)
    for m in _SPAN_RE_V2.finditer(scrubbed):
        m_start, m_end = m.span()
        while ts_idx < n_ts and ts_bounds[ts_idx][1] <= m_start:
            ts_idx += 1
        pos, j = m_start, ts_idx
        while j < n_ts and ts_bounds[j][0] < m_end:
            s, e = ts_bounds[j]
            if pos < s:
                _span_piece_tokens_v2(scrubbed[pos:s], not judge, out, version)
            _span_piece_tokens_v2(scrubbed[max(pos, s):min(e, m_end)], True, out, version)
            pos = min(e, m_end)
            if e > m_end:
                break  # the date-time continues into the next span: keep the cursor on it
            j += 1
        if pos < m_end:
            _span_piece_tokens_v2(scrubbed[pos:m_end], not judge, out, version)
    return out


def _span_piece_tokens_v2(raw: str, in_ts: bool, out: list[str], version: int = TOKENIZER_VERSION_V2) -> None:
    """Append the v2/v3 tokens of one span piece (`in_ts` = exempt from the secret filter: wholly
    inside an ISO date-time, or a `_grammar_tokens(judge=False)` path); v3
    judges the whole span with its original case (`is_secret_like` lowercases for every v2 rule)."""
    orig = raw.lstrip("$€£¥").strip(".,")
    # A non-ASCII letter/digit next to an ASCII digit (`12.5K` Kelvin sign, `12.5٢`) skips the span
    # whole; an ordinary non-ASCII word (`café`) keeps its ASCII word runs exactly as v1 does.
    if not orig or (
        any(not ch.isascii() and ch.isalnum() for ch in orig) and any("0" <= ch <= "9" for ch in orig)
    ):
        return
    body = orig.lower()
    if not in_ts and is_secret_like(body if version == TOKENIZER_VERSION_V2 else orig, version=version):
        return
    for tok in _span_tokens_v2(body):
        tok = tok.strip("_")
        if (
            (len(tok) >= 2 or (len(tok) == 1 and tok.isdigit()))
            and tok not in _STOPWORDS_V2
            and (in_ts or not is_secret_like(tok, version=version))
        ):
            out.append(tok)


def _find_split_point(data: bytes, target_end: int, min_end: int) -> int:
    """Find a stable content-defined boundary near target_end without domain parsers.

    Priority:
      1. Blank line (\\n\\n) in [min_end, target_end] (closest to target_end)
      2. Single newline (\\n) in [min_end, target_end]
      3. ASCII whitespace in [min_end, target_end]
      4. Rolling content hash anchor (Fowler-Noll-Vo mod 256 == 0) for unspaced blobs
      5. Hard UTF-8 character boundary at target_end
    """
    window = data[min_end:target_end]
    for sep in (b"\n\n", b"\r\n\r\n"):
        pos = window.rfind(sep)
        if pos != -1:
            return min_end + pos + len(sep)
    pos = window.rfind(b"\n")
    if pos != -1:
        return min_end + pos + 1
    for i in range(len(window) - 1, -1, -1):
        if window[i] in (32, 9):  # space or tab
            return min_end + i + 1
    # Content-defined rolling hash fallback for dense/unspaced text
    h = 2166136261
    best = -1
    for i, b in enumerate(window):
        h = ((h ^ b) * 16777619) & 0xFFFFFFFF
        if (h & 0xFF) == 0:
            best = min_end + i + 1
    if best != -1:
        return best
    # Ensure we do not split inside a multi-byte UTF-8 sequence
    end = target_end
    while end > min_end and (data[end] & 0xC0) == 0x80:
        end -= 1
    return end


def _line_end(line_start: int, span: bytes) -> int:
    """Inclusive 1-indexed last line of span; a trailing newline ends its own line."""
    nl = span.count(b"\n")
    return line_start + nl - (1 if nl > 0 and span.endswith(b"\n") else 0)


def chunk_bytes(
    source_id: str,
    data: bytes,
    *,
    source_version: str | None = None,
    min_bytes: int = 300,
    max_bytes: int = 1024,
    overlap_bytes: int = 0,
) -> list[RawUnit]:
    """Segment arbitrary raw bytes into anchored, verifiable byte-span units."""
    if min_bytes <= 0 or max_bytes < min_bytes:
        raise ValueError("require 0 < min_bytes <= max_bytes")
    if overlap_bytes < 0 or overlap_bytes >= min_bytes:
        raise ValueError("require 0 <= overlap_bytes < min_bytes")

    ver = source_version or sha256_bytes(data)[:16]
    n = len(data)
    if n == 0:
        return []
    if n <= max_bytes:
        return [
            RawUnit(
                source_id=source_id,
                source_version=ver,
                byte_start=0,
                byte_end=n,
                sha256=sha256_bytes(data),
                text=data.decode("utf-8", errors="replace"),
                line_start=1,
                line_end=_line_end(1, data),
            )
        ]

    units: list[RawUnit] = []
    start = 0
    line_base, line_pos = 1, 0  # running newline count avoids O(n^2) rescans
    while start < n:
        if n - start <= max_bytes:
            end = n
        else:
            min_end = min(start + min_bytes, n)
            target_end = min(start + max_bytes, n)
            end = _find_split_point(data, target_end, min_end)
            if end <= start:
                end = target_end
            whole = _utf8_back(data, end, max(start + 1, end - 3))  # a UTF-8 character has at most 3 such bytes
            if (data[whole] & 0xC0) != 0x80:  # else this is not UTF-8, and any cut is as good
                end = whole
        span = data[start:end]
        line_base += data.count(b"\n", line_pos, start)
        line_pos = start
        units.append(
            RawUnit(
                source_id=source_id,
                source_version=ver,
                byte_start=start,
                byte_end=end,
                sha256=sha256_bytes(span),
                text=span.decode("utf-8", errors="replace"),
                line_start=line_base,
                line_end=_line_end(line_base, span),
            )
        )
        if end >= n:
            break
        nxt = max(start + 1, end - overlap_bytes) if overlap_bytes > 0 else end
        # Snap nxt forward to a clean UTF-8 boundary
        while nxt < n and (data[nxt] & 0xC0) == 0x80:
            nxt += 1
        start = nxt
    return units


def _utf8_back(data: bytes, pos: int, floor: int) -> int:
    """`pos` moved back (never below `floor`) onto a UTF-8 character boundary."""
    while floor < pos < len(data) and (data[pos] & 0xC0) == 0x80:
        pos -= 1
    return pos


def _utf8_forward(data: bytes, pos: int) -> int:
    """`pos` moved forward onto a UTF-8 character boundary (or the end)."""
    while pos < len(data) and (data[pos] & 0xC0) == 0x80:
        pos += 1
    return pos


def utf8_chunk_spans(
    data: bytes, *, min_bytes: int = 300, max_bytes: int = 1024, overlap_bytes: int = 0,
) -> list[tuple[int, int]]:
    """`chunk_bytes` segmentation for STRICT UTF-8 text (derived container segments only).

    Same split preferences as `_find_split_point`, but every split candidate (rolling-hash anchor
    and hard fallback included) and every overlap restart is snapped onto a UTF-8 character
    boundary, with strict forward progress, so every span decodes with `errors="strict"`. `chunk_bytes`
    snaps only a cut that would split a character, and accepts bytes that are not UTF-8."""
    if min_bytes <= 0 or max_bytes < min_bytes:
        raise ValueError("require 0 < min_bytes <= max_bytes")
    if overlap_bytes < 0 or overlap_bytes >= min_bytes:
        raise ValueError("require 0 <= overlap_bytes < min_bytes")
    n = len(data)
    spans: list[tuple[int, int]] = []
    start = 0
    while start < n:
        if n - start <= max_bytes:
            end = n
        else:
            min_end = min(start + min_bytes, n)
            target_end = min(start + max_bytes, n)
            end = _utf8_back(data, _find_split_point(data, target_end, min_end), start)
            if end <= start:  # cannot happen for valid UTF-8 (a char is <= 4 bytes < min_bytes)
                end = _utf8_forward(data, target_end)
        spans.append((start, end))
        if end >= n:
            break
        nxt = max(start + 1, end - overlap_bytes) if overlap_bytes > 0 else end
        start = _utf8_forward(data, nxt)
    return spans


CONTAINER_SUFFIXES = {".pdf": "pdf", ".docx": "docx", ".xlsx": "xlsx"}  # no other spreadsheet format is read
DERIVED_SEGMENT_JOINER = b"\n\n"  # logical-document separator between extracted segments


def container_kind(source_id: str | Path) -> str | None:
    """"pdf" / "docx" / "xlsx" for a container source path (case-insensitive suffix), else None. The `~$name.xlsx` that Excel
    keeps beside an open workbook is none: it only names who has it open."""
    path = Path(str(source_id))
    kind = CONTAINER_SUFFIXES.get(path.suffix.lower())
    return None if kind == "xlsx" and path.name.startswith("~$") else kind


def derived_logical_document(segments: Any) -> tuple[bytes, tuple[int, ...]]:
    """`(joined, offsets)`: every extracted segment's UTF-8 bytes joined by `DERIVED_SEGMENT_JOINER`
    into ONE logical document, and the start offset of each segment inside it (same order)."""
    offsets: list[int] = []
    parts: list[bytes] = []
    pos = 0
    for i, seg in enumerate(segments):
        if i:
            parts.append(DERIVED_SEGMENT_JOINER)
            pos += len(DERIVED_SEGMENT_JOINER)
        offsets.append(pos)
        parts.append(seg.utf8_bytes)
        pos += len(seg.utf8_bytes)
    return b"".join(parts), tuple(offsets)


def chunk_derived(
    source_id: str,
    extracted: Any,
    *,
    min_bytes: int = 300,
    max_bytes: int = 1024,
    overlap_bytes: int = 0,
) -> list[RawUnit]:
    """Derived units of ONE extracted container (`extract.ContainerExtract`), segment by segment.

    Each unit names its segment `locator`, a UTF-8 span inside that segment's extracted bytes, and
    `sha256(seg[utf8_start:utf8_end])` (the `derived_span_sha256`), bound to the container's full
    `file_sha256` and pinned `extractor_spec_sha256`. `text` is the strict UTF-8 decode of the
    ORIGINAL span (callers redact it over the whole logical document); lines are unknown (0)."""
    fsha, spec = extracted.file_sha256, extracted.extractor_spec_sha256
    ver = fsha[:16]
    units: list[RawUnit] = []
    for seg in extracted.segments:
        data = seg.utf8_bytes
        for a, b in utf8_chunk_spans(data, min_bytes=min_bytes, max_bytes=max_bytes, overlap_bytes=overlap_bytes):
            span = data[a:b]
            units.append(RawUnit(
                source_id=source_id, source_version=ver, byte_start=a, byte_end=b, sha256=sha256_bytes(span),
                text=span.decode("utf-8", errors="strict"), kind="derived", locator=seg.locator,
                file_sha256=fsha, extractor_spec_sha256=spec,
            ))
    return units


def subspan_texts(text: str, max_subspans: int = 4) -> list[str]:
    """Split one unit into up to max_subspans generic sub-segments for multivector codes."""
    t = text.strip()
    if not t:
        return [""]
    if len(t) < 160 or max_subspans <= 1:
        return [t]
    # Split evenly by character count snapping to nearest space
    k = min(max_subspans, max(2, len(t) // 120))
    step = len(t) / k
    out: list[str] = []
    prev = 0
    for idx in range(1, k):
        cut = int(round(idx * step))
        sp = t.find(" ", cut)
        if sp != -1 and sp - cut < 40:
            cut = sp
        piece = t[prev:cut].strip()
        if piece:
            out.append(piece)
        prev = cut
    tail = t[prev:].strip()
    if tail:
        out.append(tail)
    return out or [t]


_IGNORE_DIRS = (
    ".git",
    ".atlas",
    ".blackboard",
    ".benchmarks",
    "__pycache__",
    "node_modules",
    ".venv",
    "venv",
    "data_local",
    # Generated output, build products and tool caches (never source material).
    ".next",
    "dist",
    "build",
    "out",
    "coverage",
    "target",
    ".nuxt",
    ".svelte-kit",
    ".turbo",
    ".cache",
    ".parcel-cache",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
    ".tox",
    ".eggs",
)
DEFAULT_EXCLUDE_DIRS = _IGNORE_DIRS  # the shared default of every corpus walk
# Credential files excluded by default (`ignore_secrets`), by file name, case-insensitively: `.env` and
# `.env.*` except these templates, private-key / keystore suffixes, and default SSH private-key names.
_ENV_TEMPLATES = frozenset({".env.example", ".env.sample", ".env.template", ".env.dist", ".env.defaults"})
_SECRET_FILE_SUFFIXES = (".pem", ".key", ".p12", ".pfx")
_SECRET_FILE_NAMES = frozenset({".env", "id_rsa", "id_ed25519"})
# Protected evaluator directories: never scanned (whatever `ignore_dirs` a caller passes) and never
# accepted as, or inside, an explicit corpus root or direct file addition. Matched case-insensitively.
PROTECTED_EVAL_DIRS = frozenset({"sealed_gold", "gold_standard"})


def _path_segments(p: str | Path) -> set[str]:
    """Every segment of `p` from `Path.parts` AND from splitting its string (extended-length prefixes
    stripped) on both `\\` and `/`, so a Windows UNC host/share (folded into the `Path` anchor, e.g.
    `\\\\host\\sealed_gold\\`) is still seen as separate segments."""
    return {*Path(p).parts, *_strip_extended_prefix(str(p)).replace("\\", "/").split("/")}


def reject_protected_eval_path(path: str | Path, what: str = "path") -> None:
    """Raise ValueError if any segment of raw or resolved `path` is a protected evaluator directory.

    The raw spelling is checked first, before `resolve()` may touch a (possibly remote) filesystem."""
    def _check(p: str | Path) -> None:
        hit = next((s for s in sorted(_path_segments(p)) if s.lower() in PROTECTED_EVAL_DIRS), None)
        if hit is not None:
            raise ValueError(f"{what} {p} is inside protected evaluator directory {hit!r} (fail-closed)")

    _check(path)
    _check(Path(path).resolve())


_WIN_EXTENDED_UNC, _WIN_EXTENDED = "\\\\?\\UNC\\", "\\\\?\\"
_FILE_READ_ATTRIBUTES, _FILE_SHARE_ALL, _OPEN_EXISTING = 0x80, 0x7, 3
_FILE_FLAG_BACKUP_SEMANTICS, _FILE_FLAG_OPEN_REPARSE_POINT = 0x02000000, 0x00200000
_FILE_ATTRIBUTE_DIRECTORY, _FILE_ATTRIBUTE_REPARSE_POINT = 0x10, 0x400
_FILE_LIST_DIRECTORY, _FILE_SHARE_READ_WRITE, _IO_REPARSE_TAG_SYMLINK = 0x1, 0x3, 0xA000000C
_FILE_FULL_DIRECTORY_INFO, _ERROR_FILE_NOT_FOUND, _ERROR_NO_MORE_FILES = 14, 2, 18


@functools.lru_cache(maxsize=1)
def _kernel32() -> Any:
    import ctypes
    from ctypes import wintypes

    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.GetFinalPathNameByHandleW.argtypes = [wintypes.HANDLE, wintypes.LPWSTR, wintypes.DWORD, wintypes.DWORD]
    k32.GetFinalPathNameByHandleW.restype = wintypes.DWORD
    k32.CreateFileW.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, wintypes.LPVOID,
                                wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE]
    k32.CreateFileW.restype = wintypes.HANDLE
    k32.GetFileInformationByHandle.argtypes = [wintypes.HANDLE, wintypes.LPVOID]
    k32.GetFileInformationByHandle.restype = wintypes.BOOL
    k32.CloseHandle.argtypes = [wintypes.HANDLE]
    k32.CloseHandle.restype = wintypes.BOOL
    k32.GetFileInformationByHandleEx.argtypes = [wintypes.HANDLE, ctypes.c_int, wintypes.LPVOID, wintypes.DWORD]
    k32.GetFileInformationByHandleEx.restype = wintypes.BOOL
    return k32


def _win_final_path(handle: int) -> Path:
    """GetFinalPathNameByHandleW on an open Windows handle, extended-length prefix removed."""
    import ctypes

    k32, size = _kernel32(), 512
    while True:
        buf = ctypes.create_unicode_buffer(size)
        n = k32.GetFinalPathNameByHandleW(handle, buf, size, 0)
        if n == 0:
            raise ctypes.WinError(ctypes.get_last_error())
        if n < size:
            break
        size = n + 1  # short buffer: n is the required size
    return Path(_strip_extended_prefix(buf.value))


def _strip_extended_prefix(text: str) -> str:
    """Windows extended-length spelling -> ordinary spelling (extended UNC -> `\\\\server`, extended
    local -> plain drive path)."""
    if text.startswith(_WIN_EXTENDED_UNC):
        return "\\\\" + text[len(_WIN_EXTENDED_UNC):]
    if text.startswith(_WIN_EXTENDED):
        return text[len(_WIN_EXTENDED):]
    return text


def _canonical_compare_str(path: str | Path) -> str:
    """Exact comparison spelling of a path: on Windows the extended-length prefixes are stripped
    exactly as `_win_final_path` strips them; every component keeps its exact case (no
    `normcase`, no case-insensitive `WindowsPath.__eq__`). POSIX: `str(path)` verbatim."""
    return _strip_extended_prefix(str(path)) if os.name == "nt" else str(path)


def _canonical_handle_path(fd: int) -> Path:
    """Kernel-reported canonical path of an OPEN file descriptor (never a pathname re-resolution).

    Windows: GetFinalPathNameByHandleW on the descriptor's OS handle. Linux: /proc/self/fd
    (a deleted or anonymous target fails closed). macOS: fcntl F_GETPATH. Raises OSError when
    no handle-bound verifier is available, so callers fail closed instead of trusting a path."""
    if os.name == "nt":
        import msvcrt

        return _win_final_path(msvcrt.get_osfhandle(fd))
    if sys.platform.startswith("linux"):
        target = os.readlink(f"/proc/self/fd/{fd}")
        if target.endswith(" (deleted)") or not target.startswith("/"):
            raise OSError(f"handle-bound canonical path unavailable for {target!r}")
        return Path(target)
    if sys.platform == "darwin":
        import fcntl

        raw = fcntl.fcntl(fd, getattr(fcntl, "F_GETPATH", 50), bytes(1024))
        return Path(os.fsdecode(raw.split(b"\0", 1)[0]))
    raise OSError("handle-bound canonical path verification unavailable")


@contextlib.contextmanager
def _open_folder(path: str | Path, *, pin: bool = False) -> Iterator[tuple[int, Callable[[], Path]]]:
    """An open handle of a folder (a descriptor, or on Windows an OS handle) and what tells the kernel's canonical path
    of THAT handle at any moment. A final symlink, junction or other reparse point is rejected (OSError).

    What is listed through the handle is in that very folder, wherever its path leads by then. `pin`: on Windows nobody
    can rename or delete the folder, or one that it is in, while it is open."""
    if os.name == "nt":
        import ctypes

        k32 = _kernel32()
        handle = k32.CreateFileW(str(path), _FILE_READ_ATTRIBUTES | _FILE_LIST_DIRECTORY,
                                 _FILE_SHARE_READ_WRITE if pin else _FILE_SHARE_ALL, None, _OPEN_EXISTING,
                                 _FILE_FLAG_BACKUP_SEMANTICS | _FILE_FLAG_OPEN_REPARSE_POINT, None)
        if handle is None or handle == ctypes.c_void_p(-1).value:
            raise ctypes.WinError(ctypes.get_last_error())
        try:
            info = (ctypes.c_uint32 * 13)()  # BY_HANDLE_FILE_INFORMATION; [0] = dwFileAttributes
            if not k32.GetFileInformationByHandle(handle, ctypes.byref(info)):
                raise ctypes.WinError(ctypes.get_last_error())
            if info[0] & _FILE_ATTRIBUTE_REPARSE_POINT:
                raise OSError(f"{path} is a reparse point (symlink/junction)")
            if not info[0] & _FILE_ATTRIBUTE_DIRECTORY:
                raise NotADirectoryError(f"{path} is not a directory")
            yield handle, lambda: _win_final_path(handle)
        finally:
            k32.CloseHandle(handle)
        return
    flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_CLOEXEC", 0)
    fd = os.open(path, flags)
    try:
        yield fd, lambda: _canonical_handle_path(fd)
    finally:
        os.close(fd)


def _canonical_dir_path(path: str | Path) -> Path:
    """Kernel-reported canonical path of a directory opened without following a final
    symlink/junction; a reparse point or symlink at `path` is rejected (OSError)."""
    with _open_folder(path) as (_, where):
        return where()


def plain_child_dir(folder: Path) -> Path:
    """The real path of `folder`, which must be a plain folder right inside a plain folder: OSError if either is a link
    or a junction, or leads anywhere else; FileNotFoundError if there is none."""
    parent, real = _canonical_dir_path(folder.parent), _canonical_dir_path(folder)
    if str(real) != str(parent / folder.name):
        raise OSError(f"{folder} leads elsewhere")
    return real


class CustodyViolationError(OSError):
    """A handle-bound custody check failed (handle outside the root, inside an exclude, or no
    handle verifier). Never a transient read error: callers abort before any side effect."""


def _norm_compare_path(path: str | Path) -> Path:
    """`path` in its exact comparison spelling (Windows extended-length prefix stripped, case kept)."""
    return Path(_canonical_compare_str(path))


def _within(path: Path, root: Path) -> bool:
    """Case-preserving path containment (never folds case on case-sensitive NTFS dirs); a Windows
    extended-length spelling on either side never changes the answer."""
    p_parts, r_parts = _norm_compare_path(path).parts, _norm_compare_path(root).parts
    return len(p_parts) >= len(r_parts) and p_parts[:len(r_parts)] == r_parts


def _is_link_or_junction(p: str | Path) -> bool:
    """Symlink or Windows junction; without `os.path.isjunction` (Python < 3.12) Windows falls
    back to the lstat reparse-point attribute (fail closed: every reparse point is a link)."""
    if os.path.islink(p):
        return True
    if hasattr(os.path, "isjunction"):
        return os.path.isjunction(p)
    if os.name == "nt":
        try:
            attrs = getattr(os.lstat(p), "st_file_attributes", 0)
        except OSError:
            return False
        return bool(attrs & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", _FILE_ATTRIBUTE_REPARSE_POINT))
    return False


def _open_handle_bound(path: str | Path) -> tuple[BinaryIO, os.stat_result, Path]:
    """Open `path` read-only ONCE (no final-symlink follow, non-blocking on POSIX so a FIFO swap
    can never block before `fstat`) and return `(stream, fstat, kernel canonical path)` of THAT
    handle; non-regular files are rejected. Callers verify the canonical path before reading a
    single byte from `stream`. An unavailable handle verifier raises `CustodyViolationError`."""
    flags = os.O_RDONLY | getattr(os, "O_BINARY", 0) | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_CLOEXEC", 0)
    if os.name != "nt":
        flags |= getattr(os, "O_NONBLOCK", 0)
    stream = os.fdopen(os.open(path, flags), "rb")
    try:
        st = os.fstat(stream.fileno())
        if not stat.S_ISREG(st.st_mode):
            raise OSError(f"{path} is not a regular file")
        try:
            actual = _canonical_handle_path(stream.fileno())
        except CustodyViolationError:
            raise
        except OSError as exc:
            raise CustodyViolationError(f"handle-bound verification unavailable for {path}: {exc}") from exc
        return stream, st, actual
    except BaseException:
        stream.close()
        raise


_UNCHANGED = object()  # `_read_scanned_file` verdict: content sha256 equals the expected digest
_BINARY = None  # policy exclusion verdict: not admissible text (the legacy `None` verdict)
_OVERSIZED = object()  # policy exclusion verdict: more than `max_file_bytes`
_TEXT = object()  # `_TextAdmissionClassifier` verdict: admissible text (so far, before `eof()`)
_STREAM_CHUNK = 65_536
_BINARY_PROBE_BYTES = 4096
# Conservative stray-NUL `.txt` exception (every limit applies only once a NUL has been seen).
_TXT_MAX_NULS = 64
_TXT_MAX_DENSITY_DIV = 200  # NUL and control-byte counts each <= 0.5% of the file (integer test)
_TXT_NUL_WINDOW = 16  # every 16-byte window holds fewer than 4 NULs
_TXT_HEAD_BYTES = 8
_TXT_NUL_REJECT_HEADS = (
    b"\xff\xfe", b"\xfe\xff", b"\xff\xfe\x00\x00", b"\x00\x00\xfe\xff",  # UTF-16 / UTF-32 BOMs
    b"%PDF-", b"PK\x03\x04", b"\x89PNG\r\n\x1a\n", b"GIF87a", b"GIF89a", b"\xff\xd8\xff", b"MZ", b"\x7fELF",
    b"\x93NUMPY", b"\x1f\x8b",
)
_TXT_CTRL_BYTES = bytes(b for b in range(32) if b not in (0, 9, 10, 12, 13))  # C0 minus NUL, \t \n \x0c \r


def _is_txt(path: str | Path) -> bool:
    return Path(path).suffix.lower() == ".txt"


class _TextAdmissionClassifier:
    """The ONE scanner admission policy, fed the bytes of one file in order (any chunking).

    Non-`.txt` (legacy, unchanged): a NUL in the first 4 KB is `_BINARY`, else more than
    `max_file_bytes` is `_OVERSIZED`. A `.txt` with zero NULs is admitted exactly as before (even
    invalid UTF-8). A `.txt` holding NULs is admitted only as stray NULs in real text: no NUL pair,
    fewer than 4 NULs in any 16-byte window, at most 64 NULs, no UTF-16/32 BOM or binary magic head,
    strict UTF-8 over the whole file, and NULs and other control bytes each <= 0.5% of the file.

    Every `.txt` rule is judged only on the first `max_file_bytes` bytes and every mid-stream rule is
    monotone, so the verdict (including `_BINARY` before `_OVERSIZED`) is a function of the bytes
    alone: the streaming digest and a full read agree for any chunk size. The decision never alters
    a byte; `RawUnit` blanks NULs only in its index text.
    """

    __slots__ = ("is_txt", "cap", "total", "head", "nuls", "ctrl", "recent", "utf8_ok", "nul_tripped", "decoder")

    def __init__(self, is_txt: bool, max_file_bytes: int) -> None:
        self.is_txt, self.cap = bool(is_txt), max_file_bytes
        self.total = self.nuls = self.ctrl = 0
        self.head = b""
        self.recent: tuple[int, ...] = ()  # absolute offsets of the last (up to 3) NULs
        self.utf8_ok, self.nul_tripped = True, False
        self.decoder = codecs.getincrementaldecoder("utf-8")("strict") if self.is_txt else None

    def feed(self, chunk: bytes) -> object:
        """`_TEXT` (keep reading), `_BINARY`, or `_OVERSIZED` after the next bytes of the file."""
        if not self.is_txt:
            if self.total < _BINARY_PROBE_BYTES and b"\x00" in chunk[:_BINARY_PROBE_BYTES - self.total]:
                return _BINARY
        else:
            self._scan_txt(chunk[:max(0, self.cap - self.total)])
            if self._txt_binary():
                return _BINARY
        self.total += len(chunk)
        return _OVERSIZED if self.total > self.cap else _TEXT

    def eof(self) -> object:
        """Final verdict once every byte was fed without an exclusion: `_TEXT` or `_BINARY`."""
        if not self.is_txt or self.nuls == 0:
            return _TEXT
        if self.utf8_ok:
            try:
                self.decoder.decode(b"", final=True)
            except UnicodeDecodeError:
                self.utf8_ok = False
        if (
            self._txt_binary() or self.nuls * _TXT_MAX_DENSITY_DIV > self.total
            or self.ctrl * _TXT_MAX_DENSITY_DIV > self.total
        ):
            return _BINARY
        return _TEXT

    def _scan_txt(self, part: bytes) -> None:
        if len(self.head) < _TXT_HEAD_BYTES:
            self.head += part[:_TXT_HEAD_BYTES - len(self.head)]
        if self.utf8_ok:
            try:
                self.decoder.decode(part)
            except UnicodeDecodeError:
                self.utf8_ok = False
        self.ctrl += len(part) - len(part.translate(None, _TXT_CTRL_BYTES))
        i = part.find(0)
        while i >= 0 and not self.nul_tripped:  # at most `_TXT_MAX_NULS + 1` iterations per file
            pos, r = self.total + i, self.recent
            self.nuls += 1
            if (r and pos - r[-1] == 1) or (len(r) == 3 and pos - r[0] < _TXT_NUL_WINDOW) or self.nuls > _TXT_MAX_NULS:
                self.nul_tripped = True
            self.recent = (r + (pos,))[-3:]
            i = part.find(0, i + 1)

    def _txt_binary(self) -> bool:
        return self.nuls > 0 and (
            self.nul_tripped or not self.utf8_ok or self.head.startswith(_TXT_NUL_REJECT_HEADS)
        )


def _classify_bytes(raw: bytes, *, is_txt: bool, max_file_bytes: int) -> object:
    """`_TextAdmissionClassifier` over one in-memory read: `_TEXT`, `_BINARY`, or `_OVERSIZED`."""
    cls = _TextAdmissionClassifier(is_txt, max_file_bytes)
    verdict = cls.feed(raw)
    return cls.eof() if verdict is _TEXT else verdict


def _verify_scanned_handle(actual: Path, path: Path, root: Path, excludes: tuple[Path, ...]) -> None:
    """Custody of one opened scanner handle: strictly inside `root`, outside every exclude, and
    canonically the EXACT enumerated `path` (case-preserving), so an in-root retarget to another
    file is refused too. Raises `CustodyViolationError`."""
    act = _canonical_compare_str(actual)

    def under(folder: Path) -> bool:  # `_within` for two normalized absolute paths, without parsing them again
        base = _canonical_compare_str(folder)
        return act == base or act.startswith(base.rstrip(os.sep) + os.sep)

    if act == _canonical_compare_str(root) or not under(root) or any(map(under, excludes)):
        raise CustodyViolationError("opened handle resolves outside the corpus root or into an excluded path")
    if act != _canonical_compare_str(path):
        raise CustodyViolationError(f"opened handle resolves to {actual}, not the enumerated path {path}")


@contextlib.contextmanager
def open_verified(path: Path, root: Path, excludes: tuple[Path, ...] = ()) -> Iterator[tuple[BinaryIO, os.stat_result]]:
    """Handle-bound `(stream, fstat)` of one enumerated file under the resolved `root`.

    The handle is verified before any byte is read and again when the block completes, so whatever the
    caller read came from exactly `path`. Raises `CustodyViolationError` otherwise."""
    stream, st, actual = _open_handle_bound(path)
    with stream:
        _verify_scanned_handle(actual, path, root, excludes)
        yield stream, st
        try:
            again = _canonical_handle_path(stream.fileno())
        except OSError as exc:
            raise CustodyViolationError(f"handle-bound verification unavailable for {path}: {exc}") from exc
        _verify_scanned_handle(again, path, root, excludes)


def _stream_digest(
    stream: BinaryIO, max_file_bytes: int, *, is_txt: bool = False, container: bool = False,
) -> tuple[str, int] | object:
    """(sha256 hex, byte length) of `stream` from offset 0 in 64 KB chunks (no resident copy);
    a policy-exclusion sentinel otherwise: `_BINARY` or `_OVERSIZED`, judged by the same
    `_TextAdmissionClassifier` as a full read (`is_txt`: the conservative stray-NUL `.txt` rule).
    `container` (an admitted PDF / DOCX): no text classification at all, only the size cap."""
    stream.seek(0)
    hasher = hashlib.sha256()
    if container:
        total = 0
        while True:
            chunk = stream.read(_STREAM_CHUNK)
            if not chunk:
                return hasher.hexdigest(), total
            total += len(chunk)
            if total > max_file_bytes:
                return _OVERSIZED
            hasher.update(chunk)
    cls = _TextAdmissionClassifier(is_txt, max_file_bytes)
    while True:
        chunk = stream.read(_STREAM_CHUNK)
        if not chunk:
            verdict = cls.eof()
            return (hasher.hexdigest(), cls.total) if verdict is _TEXT else verdict
        verdict = cls.feed(chunk)
        if verdict is not _TEXT:
            return verdict
        hasher.update(chunk)


def _read_scanned_file(
    path: Path, root: Path, excludes: tuple[Path, ...], max_file_bytes: int,
    expected_sha256: str | None = None, *, container: bool = False,
) -> bytes | object:
    """Handle-bound scanner read: `_OVERSIZED` = over the cap by `fstat` (policy exclusion, never
    read); bytes otherwise (the caller classifies an over-cap / NUL-headed read); OSError for a
    non-regular file; `CustodyViolationError` when the opened handle is not strictly inside
    `root`, outside every exclude, and exactly the enumerated `path`, or cannot be verified.

    A full read raises OSError when the file's size or modification time moved under it.
    With `expected_sha256`, the file is first streamed through SHA-256 (nothing resident): a
    match returns `_UNCHANGED`; binary / oversized returns `_BINARY` / `_OVERSIZED`; 0 bytes returns b"". On a
    mismatch the SAME descriptor is rewound, its handle re-verified, and the bytes re-read
    (bounded) must reproduce the streamed length and digest; a concurrent mutation gets one
    retry, then raises OSError (a transient read error, never a deletion). The handle is always verified both
    before the first byte is read and after the last.

    `container` (an admitted PDF / DOCX): the cap is the pinned extractor `MAX_CONTAINER_BYTES`
    (never `max_file_bytes`) and the bytes are never text-classified, on the streamed and the full
    read path alike."""
    is_txt = _is_txt(path) and not container
    if container:
        max_file_bytes = _MAX_CONTAINER_BYTES
    stream, st, actual = _open_handle_bound(path)
    with stream:
        _verify_scanned_handle(actual, path, root, excludes)
        if st.st_size > max_file_bytes:
            return _OVERSIZED

        def recheck_handle() -> None:  # the handle may be renamed/moved at any point while open
            try:
                again = _canonical_handle_path(stream.fileno())
            except OSError as exc:
                raise CustodyViolationError(f"handle-bound verification unavailable for {path}: {exc}") from exc
            _verify_scanned_handle(again, path, root, excludes)

        if expected_sha256 is None:
            raw = stream.read(st.st_size + 1)  # a read reserves all it may return, so not the whole cap
            recheck_handle()
            now = os.fstat(stream.fileno())
            if (now.st_mtime_ns, now.st_size) != (st.st_mtime_ns, st.st_size):
                raise OSError(f"{path}: file modified while it was being read")
            return raw

        # Every verdict (binary/oversized, empty, unchanged, raw bytes) is accepted only after the
        # handle is re-verified as the enumerated path, so a moved file never retires its path.
        for _attempt in (0, 1):
            if _attempt:
                recheck_handle()
            # `is_txt` / `container` are passed only when set, so plain calls keep the 2-argument form.
            probe = (_stream_digest(stream, max_file_bytes, is_txt=True) if is_txt
                     else _stream_digest(stream, max_file_bytes, container=True) if container
                     else _stream_digest(stream, max_file_bytes))
            recheck_handle()
            if probe is _BINARY or probe is _OVERSIZED:
                return probe
            digest, total = probe
            if total == 0:
                return b""
            if digest == expected_sha256:
                return _UNCHANGED
            stream.seek(0)
            recheck_handle()
            raw = stream.read(max_file_bytes + 1)
            recheck_handle()
            if len(raw) == total and sha256_bytes(raw) == digest:
                return raw
        raise OSError(f"{path}: file modified concurrently during scan")


# ------------------------------------------------------------------ scan exclusion policy


GITIGNORE_NAME = ".gitignore"
MAX_GITIGNORE_BYTES = 1 << 20


class IgnorePolicyError(CustodyViolationError):
    """The exclusion policy could not be evaluated (unreadable, linked, oversized, wrongly encoded or
    malformed `.gitignore`; one line with a NUL byte is skipped). Aborts the whole scan: never a per-file error, never "no rules"."""


def _is_secret_file_name(name: str) -> bool:
    low = name.lower()
    return (low in _SECRET_FILE_NAMES or low.endswith(_SECRET_FILE_SUFFIXES)
            or (low.startswith(".env.") and low not in _ENV_TEMPLATES))


def _compile_component(glob: str, *, escapes: bool) -> str | re.Pattern[str]:
    """One path component of a pattern: the literal string itself, or a compiled regex for `*`, `?`
    and `[...]` (`!` / `^` negate). Exact case. `escapes`: a backslash quotes the next character
    (`.gitignore`); otherwise it is an ordinary character. ValueError on malformed syntax."""
    parts: list[str | None] = [""]  # regex text between `*` wildcards (None marks one `*`)
    literal: list[str] = []
    wild = False
    i, n = 0, len(glob)
    while i < n:
        c = glob[i]
        i += 1
        if c == "\\" and escapes:
            if i == n:
                raise ValueError("trailing backslash")
            c = glob[i]
            i += 1
        elif c == "*":
            wild = True
            if parts[-1] != "" or len(parts) == 1:
                parts += [None, ""]
            continue
        elif c == "?":
            wild = True
            parts[-1] += "."
            continue
        elif c == "[":
            wild = True
            negate = i < n and glob[i] in "!^"
            i += negate
            items: list[tuple[str, bool]] = []  # (character, quoted)
            first = True
            while True:
                if i >= n:
                    raise ValueError("unterminated character class")
                c = glob[i]
                i += 1
                if c == "]" and not first:
                    break
                first = False
                if c == "[" and i < n and glob[i] in ":.=":
                    raise ValueError("unsupported POSIX character class")
                quoted = c == "\\" and escapes
                if quoted:
                    if i >= n:
                        raise ValueError("unterminated character class")
                    c = glob[i]
                    i += 1
                items.append((c, quoted))
            body, k = "", 0
            while k < len(items):
                lo = items[k][0]
                if k + 2 < len(items) and items[k + 1] == ("-", False):
                    hi = items[k + 2][0]
                    if hi < lo:
                        raise ValueError("reversed character range")
                    body += f"{re.escape(lo)}-{re.escape(hi)}"
                    k += 3
                else:
                    body += _class_escape(lo)
                    k += 1
            parts[-1] += f"[{'^' if negate else ''}{body}]"
            continue
        literal.append(c)
        parts[-1] += re.escape(c)
    if not wild:
        return "".join(literal)
    # Each `*` takes the shortest text up to the next fixed part, atomically: no backtracking blow-up.
    fixed = [p for p in parts if p is not None]
    rx = fixed[0]
    if len(fixed) > 1:
        rx += "".join(f"(?>.*?{p})" for p in fixed[1:-1]) + ".*" + fixed[-1]
    return re.compile(rx, re.DOTALL)


def _class_escape(c: str) -> str:
    return "\\" + c if c in "\\]^-[&~|" else c


@dataclass(frozen=True)
class _PathRule:
    """One compiled pattern over the components of a root-relative path. `segments` holds literal
    strings, component regexes, and None for `**` (zero or more components). An unanchored rule has
    one segment and is tested against the entry's own name."""

    segments: tuple[str | re.Pattern[str] | None, ...]
    anchored: bool
    dir_only: bool
    negated: bool = False

    def matches(self, parts: tuple[str, ...], is_dir: bool) -> bool:
        if self.dir_only and not is_dir:
            return False
        segs = self.segments
        if not self.anchored:
            return _component_matches(segs[0], parts[-1])
        # Greedy two-pointer match: only the latest `**` is ever revisited (no exponential retry).
        si = pi = 0
        star, mark = -1, 0
        while pi < len(parts):
            if si < len(segs) and segs[si] is None:
                star, mark = si, pi
                si += 1
            elif si < len(segs) and _component_matches(segs[si], parts[pi]):
                si += 1
                pi += 1
            elif star >= 0:
                mark += 1
                si, pi = star + 1, mark
            else:
                return False
        return all(s is None for s in segs[si:])


def _component_matches(seg: str | re.Pattern[str] | None, name: str) -> bool:
    if seg is None:
        return True
    return seg == name if isinstance(seg, str) else seg.fullmatch(name) is not None


def _compile_path_rule(pattern: str, *, escapes: bool, negated: bool = False) -> _PathRule:
    """Shared grammar of `.gitignore` lines and `exclude_globs`: a trailing `/` matches directories
    only; a leading or inner `/` anchors to the base; `**` as a whole component spans components."""
    body = pattern
    dir_only = body.endswith("/")
    if dir_only:
        body = body[:-1]
    anchored = "/" in body
    if body.startswith("/"):
        body = body[1:]
    raw = body.split("/")
    if any(seg == "" for seg in raw):
        raise ValueError("empty path component")
    segs = [None if seg == "**" and anchored else _compile_component(seg, escapes=escapes) for seg in raw]
    if escapes and len(segs) > 1 and segs[-1] is None:
        segs.append(_compile_component("*", escapes=True))  # Git: `dir/**` is everything INSIDE dir
    return _PathRule(tuple(segs), anchored, dir_only, negated)


def parse_gitignore(text: str, skipped: list[int] | None = None) -> tuple[_PathRule, ...]:
    """Rules of one `.gitignore`, in file order (the last matching rule wins).

    Supported subset of the Git pattern format: blank lines and `#` comments; unquoted trailing
    spaces dropped; backslash escapes (`\\ `, `\\#`, `\\!`, ...); `!` negation; a leading or inner `/`
    anchors to the containing directory, otherwise the name matches at any depth; a trailing `/`
    matches directories only; `*`, `?` and `[...]` within one component; `**` as a whole component
    spans components (`dir/**`: everything inside `dir`). Matching is exact-case. Differences from
    Git: rules apply to tracked files too; global, `info/exclude` and parent-of-root ignore files
    are never consulted; patterns Git silently ignores as invalid (unterminated or reversed
    classes, a trailing backslash, empty components), POSIX classes such as `[[:alpha:]]`, and NUL
    bytes (anywhere, comments included) raise ValueError. With `skipped`, a single line with NUL bytes
    is left out and its number added there, unless no rule is left without it: then it is no text file."""
    rules: list[_PathRule] = []
    lines = text.removeprefix("\ufeff").split("\n")
    damaged = [n for n, line in enumerate(lines, 1) if "\x00" in line]
    if damaged and (skipped is None or len(damaged) > 1):
        raise ValueError(f"line {damaged[0]}: NUL byte" + (f", also on line {damaged[1]}" if len(damaged) > 1 else ""))
    for lineno, line in enumerate(lines, 1):
        if lineno in damaged:
            continue
        line = line.removesuffix("\r")
        end = i = 0
        while i < len(line):  # drop trailing spaces unless backslash-quoted
            if line[i] == "\\":
                i = min(i + 2, len(line))
                end = i
            else:
                i += 1
                if line[i - 1] != " ":
                    end = i
        line = line[:end]
        if not line or line.startswith("#"):
            continue
        negated = line.startswith("!")
        body = line[1:] if negated else line
        if body in ("", "/"):
            continue  # names nothing
        try:
            rules.append(_compile_path_rule(body, escapes=True, negated=negated))
        except ValueError as exc:
            raise ValueError(f"line {lineno}: {exc} in {line[:200]!r}") from exc
    if damaged:
        if not rules:
            raise ValueError(f"line {damaged[0]}: NUL byte, and there is no other rule")
        skipped += damaged
    return tuple(rules)


def compile_exclude_globs(patterns: Iterable[str]) -> tuple[_PathRule, ...]:
    """Compile explicit exclusion patterns; ValueError on a malformed one.

    Patterns are matched on scanner source ids (POSIX separators) on every platform, exact-case: a
    pattern without `/` matches any file or directory name at any depth, one with `/` is relative to
    the root, `*` / `?` / `[...]` stay within one component, `**` spans zero or more components, and a
    trailing `/` matches directories only. A backslash is an ordinary filename character: quote a
    wildcard as `[*]`."""
    if isinstance(patterns, (str, bytes)):
        raise ValueError("exclude patterns must be a list of strings, not one string")
    rules: list[_PathRule] = []
    for pat in patterns:
        if not isinstance(pat, str) or not pat or "\x00" in pat:
            raise ValueError(f"invalid exclude pattern {pat!r}")
        if any(seg in (".", "..") for seg in pat.split("/")):
            raise ValueError(f"invalid exclude pattern {pat!r}: '.' and '..' components never match")
        try:
            rules.append(_compile_path_rule(pat, escapes=False))
        except ValueError as exc:
            raise ValueError(f"invalid exclude pattern {pat!r}: {exc}") from exc
    return tuple(rules)


# What PowerShell appends to a file with `>>`: whole lines of ASCII as UTF-16LE, with or without a BOM. At least one
# line is not blank, and all of them begin where a line does; any other NUL byte is damage.
_WIDE_LINES_RE = re.compile(
    rb"(?:\A|(?<=\n))(?=(?:\xff\xfe|[\r\n]\x00)*+(?:[\x09\x20-\x7e]\x00)++(?:\r\x00)?(?:\n\x00|\Z))"
    rb"(?:(?:\xff\xfe)?(?:[\x09\x20-\x7e]\x00)*+(?:\r\x00)?(?:\n\x00|\Z))+"
)

# One directory's rules with the depth (component count) of that directory below the policy root.
_IgnoreStack = tuple[tuple[int, tuple[_PathRule, ...]], ...]


class _ScanPolicy:
    """Name-based exclusions, decided on policy-root-relative components before anything is opened.

    Precedence: directory names in `ignore_dirs` (plus the mandatory `.atlas` and protected
    evaluator names), secret file names and `exclude_globs` always exclude; `.gitignore` rules come
    last, so a `!` rule can only re-include what another `.gitignore` rule excluded."""

    def __init__(
        self, root: Path, *, ignore_dirs: Iterable[str] = (), exclude_paths: tuple[Path, ...] = (),
        exclude_globs: Iterable[str] = (), respect_gitignore: bool = True, ignore_secrets: bool = True,
    ) -> None:
        self.root, self.exclude_paths = root, exclude_paths
        self.skip = {d.lower() for d in ignore_dirs} | {".atlas"} | PROTECTED_EVAL_DIRS
        self.globs = compile_exclude_globs(exclude_globs)
        self.respect_gitignore, self.ignore_secrets = bool(respect_gitignore), bool(ignore_secrets)
        self.skipped_lines: list[tuple[str, int]] = []  # (`.gitignore`, line number) left out for a NUL byte

    def with_rules(self, directory: Path, depth: int, stack: _IgnoreStack, names: Iterable[str]) -> _IgnoreStack:
        """`stack` plus the rules of `directory`'s own `.gitignore`, when `names` (its listing) has one."""
        if not self.respect_gitignore or GITIGNORE_NAME not in names:
            return stack
        rules = self._read_gitignore(directory / GITIGNORE_NAME)
        return (*stack, (depth, rules)) if rules else stack

    def _read_gitignore(self, path: Path) -> tuple[_PathRule, ...]:
        """Handle-bound, size-bounded, strict read of one enumerated `.gitignore`: UTF-8, in which whole
        lines may be ASCII as UTF-16LE (`_WIDE_LINES_RE`), or UTF-16 with a BOM."""
        try:
            if _is_link_or_junction(path):
                raise CustodyViolationError("is a symlink/junction")
            with open_verified(path, self.root, self.exclude_paths) as (stream, st):
                if st.st_size > MAX_GITIGNORE_BYTES:
                    raise ValueError(f"exceeds {MAX_GITIGNORE_BYTES} bytes")
                raw = stream.read(MAX_GITIGNORE_BYTES + 1)
            if len(raw) > MAX_GITIGNORE_BYTES:
                raise ValueError(f"exceeds {MAX_GITIGNORE_BYTES} bytes")
            wide = raw.startswith((codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE))
            if not wide:
                raw = _WIDE_LINES_RE.sub(lambda m: m[0].replace(codecs.BOM_UTF16_LE, b"").replace(b"\0", b""), raw)
            rules = parse_gitignore(raw.decode("utf-16" if wide else "utf-8"), skipped := [])
        except (OSError, ValueError) as exc:
            what = "that line" if str(exc).startswith("line ") else "the file"
            raise IgnorePolicyError(f"cannot apply ignore rules from {path}: {exc} (fail-closed; fix or remove {what})") from exc
        for n in skipped:
            self.skipped_lines.append((path.relative_to(self.root).as_posix(), n))
            warnings.warn(f"{path}: line {n} has a NUL byte and was skipped; the other rules apply", stacklevel=2)
        return rules

    def excluded(self, parts: tuple[str, ...], is_dir: bool, stack: _IgnoreStack) -> bool:
        """Whether one entry is excluded, given that none of its parent directories is."""
        name = parts[-1]
        if name.lower() in self.skip if is_dir else (self.ignore_secrets and _is_secret_file_name(name)):
            return True
        if any(rule.matches(parts, is_dir) for rule in self.globs):
            return True
        for depth, rules in reversed(stack):
            for rule in reversed(rules):
                if rule.matches(parts[depth:], is_dir):
                    return not rule.negated
        return False

    def descend(self, parts: tuple[str, ...], *, is_dir: bool) -> _IgnoreStack | None:
        """Walk from the policy root down to the entry `parts`: None if it or any parent directory is
        excluded, else the rules inherited from every directory above it."""
        stack: _IgnoreStack = ()
        for i in range(len(parts)):
            if self.respect_gitignore:
                directory = self.root.joinpath(*parts[:i])
                try:
                    names = os.listdir(directory)
                except OSError as exc:
                    raise IgnorePolicyError(f"cannot list {directory} for ignore rules: {exc} (fail-closed)") from exc
                stack = self.with_rules(directory, i, stack, names)
            if self.excluded(parts[:i + 1], is_dir or i + 1 < len(parts), stack):
                return None
        return stack


def _resolves_outside(cand: Path, root: Path, on_error: Callable[[OSError, Path], None]) -> bool:
    """Symlink, Windows junction, or anything resolving outside `root` (fail closed)."""
    if _is_link_or_junction(cand):
        return True
    try:
        return not _within(cand.resolve(), root)
    except OSError as exc:
        on_error(exc, cand)
        return True
    except (RuntimeError, ValueError):
        return True


def _list_folder(handle: int, folder: str) -> tuple[list[str], list[str]]:
    """The names of the folders in the folder that `_open_folder` opened as `handle`, links to folders included, and of
    everything else in it. `folder` is its path, only to follow such links and for messages.

    `os.scandir` of the descriptor, except on Windows: there it takes only a path, which may lead elsewhere by now, and
    has the 8.3 short name of every entry looked up, which can take a millisecond each."""
    folders: list[str] = []
    others: list[str] = []
    if os.name != "nt":
        with os.scandir(handle) as entries:
            for entry in entries:
                try:
                    is_dir = entry.is_dir()
                except OSError:
                    is_dir = False
                (folders if is_dir else others).append(entry.name)
        return folders, others

    import ctypes

    k32, buffer = _kernel32(), ctypes.create_string_buffer(_STREAM_CHUNK)
    while k32.GetFileInformationByHandleEx(handle, _FILE_FULL_DIRECTORY_INFO, buffer, len(buffer)):
        data, at = buffer.raw, 0
        while True:  # one FILE_FULL_DIR_INFO: of a reparse point, `tag` says which kind it is
            (following,), (attributes, size, tag) = struct.unpack_from("<I", data, at), struct.unpack_from("<III", data, at + 56)
            name = data[at + 68:at + 68 + size].decode("utf-16-le", "surrogatepass")
            if name not in (".", ".."):
                is_dir = bool(attributes & _FILE_ATTRIBUTE_DIRECTORY)
                if attributes & _FILE_ATTRIBUTE_REPARSE_POINT and tag == _IO_REPARSE_TAG_SYMLINK:
                    is_dir = os.path.isdir(os.path.join(folder, name))
                (folders if is_dir else others).append(name)
            if not following:
                break
            at += following
    if (code := ctypes.get_last_error()) not in (_ERROR_NO_MORE_FILES, _ERROR_FILE_NOT_FOUND):  # or an empty drive
        raise OSError(0, ctypes.FormatError(code).strip(), folder, code)
    return folders, others


def _verify_walked_folder(actual: Path, folder: Path) -> None:
    if _canonical_compare_str(actual) != _canonical_compare_str(folder):
        raise CustodyViolationError(f"{folder} was replaced or leads elsewhere")


def _walk_policy_files(
    policy: _ScanPolicy, root: Path, on_error: Callable[[OSError, Path], None], prefix: tuple[str, ...] = (),
) -> Iterator[tuple[str, Path]]:
    """The `(source_id, path)` of `_walk_policy_stats`."""
    return ((sid, fp) for sid, fp, _ in _walk_policy_stats(policy, root, on_error, prefix))


def _walk_policy_stats(
    policy: _ScanPolicy, root: Path, on_error: Callable[[OSError, Path], None], prefix: tuple[str, ...] = (),
) -> Iterator[tuple[str, Path, tuple[int, int]]]:
    """`(source_id, path, (mtime_ns, size))` of every regular file under the resolved `root` that `policy` admits by name.

    The one traversal behind every corpus walk; nothing is opened except `.gitignore` files. Links,
    junctions and excluded directories are never entered. `prefix` is `root` relative to the policy root.
    `on_error` gets each unreadable entry: raise from it to abort, or return to skip the entry. Yields in
    walk order; callers sort by source id.

    Every folder is resolved before it is queued, and listed through a handle whose canonical path is exactly the
    expected one, both before it is listed and after its entries were examined: nothing is yielded of a folder that was
    replaced or redirected at any point since (`on_error` gets it). So a plain file in it cannot lead outside `root`:
    only an entry that is a link, a junction or another reparse point is resolved itself. Size and time come from one
    `lstat` of the file, never from its folder entry, which Windows leaves stale for hard links and for files held open."""
    root_stack = policy.descend(prefix, is_dir=True)
    if root_stack is None:
        return
    # Folders still to be visited, the next one last: its path, its components below `root`, the rules it inherits.
    pending: list[tuple[str, tuple[str, ...], _IgnoreStack]] = [(str(root), (), root_stack)]
    while pending:
        dirpath, below, stack = pending.pop()
        cur, here = Path(dirpath), (*prefix, *below)
        kept, found = [], []
        try:
            with _open_folder(cur) as (handle, where):
                _verify_walked_folder(where(), cur)
                dirnames, filenames = _list_folder(handle, dirpath)
                # Before anything here is entered or admitted: a policy failure aborts the whole walk.
                stack = policy.with_rules(cur, len(here), stack, (*dirnames, *filenames))
                for d in sorted(dirnames):
                    cand = cur / d
                    if policy.excluded((*here, d), True, stack) or _resolves_outside(cand, root, on_error):
                        continue
                    if any(_within(cand, ex) for ex in policy.exclude_paths):
                        continue
                    kept.append((os.path.join(dirpath, d), (*below, d), stack))
                for fn in sorted(filenames):
                    fp = cur / fn
                    if policy.excluded((*here, fn), False, stack):
                        continue
                    try:
                        st = fp.lstat()
                        if stat.S_ISLNK(st.st_mode) or getattr(st, "st_file_attributes", 0) & _FILE_ATTRIBUTE_REPARSE_POINT:
                            if _resolves_outside(fp, root, on_error):
                                continue
                            st = fp.stat()
                        if not stat.S_ISREG(st.st_mode):
                            continue
                    except FileNotFoundError:  # gone since it was listed
                        continue
                    except OSError as exc:  # it is there but cannot be examined: an error, never a deletion
                        on_error(exc, fp)
                        continue
                    found.append(("/".join((*below, fn)), fp, (st.st_mtime_ns, st.st_size)))
                _verify_walked_folder(where(), cur)
        except IgnorePolicyError:
            raise
        except OSError as exc:
            on_error(exc, cur)
            continue
        pending += reversed(kept)
        yield from found


def iter_admitted_files(
    root: Path, *, ignore_dirs: Iterable[str] = DEFAULT_EXCLUDE_DIRS,
) -> Iterator[tuple[str, Path]]:
    """`(source_id, path)` of every file under the resolved `root` that the default scan policy admits by
    name, whatever its content or size. Any unreadable entry raises: it must never look like a deletion."""
    def fail(exc: OSError, _path: Path) -> None:
        raise exc

    return _walk_policy_files(_ScanPolicy(root, ignore_dirs=ignore_dirs), root, fail)


def is_excluded_relpath(
    root: str | Path, source_id: str, *, is_dir: bool = False, ignore_dirs: Iterable[str] = DEFAULT_EXCLUDE_DIRS,
    exclude_globs: Iterable[str] = (), respect_gitignore: bool = True, ignore_secrets: bool = True,
) -> bool:
    """Whether a scan of `root` excludes the POSIX `source_id` or one of its parent directories by name:
    default directories, credential file names, `exclude_globs`, then `.gitignore`. Never opens the target;
    ValueError for a non-canonical path, `IgnorePolicyError` when the rules cannot be read."""
    parts = tuple(source_id.split("/"))
    if ("\\" in source_id or ":" in source_id or not source_id.isprintable()
            or any(p in ("", ".", "..") for p in parts)):
        raise ValueError(f"{source_id!r} is not a canonical relative POSIX path")
    policy = _ScanPolicy(Path(root).resolve(), ignore_dirs=ignore_dirs, exclude_globs=exclude_globs,
                         respect_gitignore=respect_gitignore, ignore_secrets=ignore_secrets)
    return policy.descend(parts, is_dir=is_dir) is None


def target_excluded(
    target: Path, policy_root: Path, *, is_dir: bool, exclude_paths: Iterable[str] = (),
    exclude_globs: Iterable[str] = (), respect_gitignore: bool = True, ignore_secrets: bool = True,
) -> bool:
    """Whether a scan of `policy_root` would exclude `target` (resolved, at or inside it) or one of its
    parent directories. Never opens `target`; raises like `scan_directory_sources` on policy failure."""
    policy = _ScanPolicy(
        policy_root, ignore_dirs=_IGNORE_DIRS, exclude_paths=tuple(Path(e).resolve() for e in exclude_paths),
        exclude_globs=exclude_globs, respect_gitignore=respect_gitignore, ignore_secrets=ignore_secrets,
    )
    parts = _norm_compare_path(target).relative_to(_norm_compare_path(policy_root)).parts
    return policy.descend(parts, is_dir=is_dir) is None


def standalone_file_excluded(source_id: str, *, exclude_globs: Iterable[str] = (), ignore_secrets: bool = True) -> bool:
    """Exclusion of one explicitly named file outside any scanned root: secret file names and
    `exclude_globs`, judged on its source id. No directory defaults and no `.gitignore` discovery."""
    policy = _ScanPolicy(Path(), exclude_globs=exclude_globs, respect_gitignore=False, ignore_secrets=ignore_secrets)
    return policy.descend(tuple(source_id.split("/")), is_dir=False) is None


@dataclass(frozen=True)
class DirectoryScan:
    """One directory scan, separated so callers never mistake a read error for a deletion.

    sources: authorized readable non-empty files; empty: authorized readable 0-byte files
    (bytes actually read); excluded: policy-excluded files (oversized / binary) that must be
    retired if previously active; errors: transient (source_id, message) read failures;
    unchanged: files whose streamed SHA-256 equals the caller's `skip_unchanged_sha256` digest
    (still present and authorized, but no bytes held); excluded_records: canonical absolute path ->
    (`"binary"` | `"oversized"`, lowercased extension) of every excluded file, so callers merging
    overlapping scans count each file once (in memory only: never serialized); deferred: admitted
    non-empty containers of a `defer_containers` scan, whose bytes `iter_scan_sources` reads later.
    Every source-id list is in code-point order of the POSIX id, the same on every platform.
    """

    sources: list[tuple[str, bytes]]
    empty: list[str]
    excluded: list[str]
    errors: list[tuple[str, str]]
    unchanged: list[str] = field(default_factory=list)
    excluded_records: dict[str, tuple[str, str]] = field(default_factory=dict)
    deferred: list[str] = field(default_factory=list)


def scan_directory_sources(
    root: str,
    *,
    max_file_bytes: int = 2_000_000,
    ignore_dirs: Iterable[str] = _IGNORE_DIRS,
    exclude_paths: Iterable[str] = (),
    expected_root: str | Path | None = None,
    skip_unchanged_sha256: Mapping[str, str] | None = None,
    scan_stats: dict[str, Any] | None = None,
    include_containers: bool = False,
    exclude_globs: Iterable[str] = (),
    respect_gitignore: bool = True,
    ignore_secrets: bool = True,
    policy_root: str | Path | None = None,
    defer_containers: bool = False,
) -> DirectoryScan:
    """The ONE canonical corpus scanner (text/code files, no domain filters).

    Fails closed on a missing root (`FileNotFoundError`) or a non-directory root
    (`NotADirectoryError`), so a typo can never be mistaken for "every file was deleted".
    Never follows symlinks or Windows junctions (files or directories) nor anything resolving
    outside the root, prunes `ignore_dirs` names plus `.atlas` and `PROTECTED_EVAL_DIRS` (always,
    even for `ignore_dirs=()`; case-insensitively, on every platform; a root at or inside a protected
    evaluator directory raises `ValueError`) and the
    absolute `exclude_paths` subtrees BEFORE reading any byte, and classifies every other
    regular file as a source, an observed empty file, a policy exclusion (oversized /
    binary: NUL in the first 4 KB, or for `.txt` anything but stray NULs in real text, see
    `_TextAdmissionClassifier`), or a transient read error.

    Custody is bound to kernel handles, not re-resolved pathnames: the root must lie outside
    every exclude (`ValueError`), its opened directory handle must be the resolved root and no
    reparse point, and every file is opened ONCE and read only after its handle's canonical path
    is verified strictly inside the root and outside every exclude. Any custody mismatch, or no
    handle-bound verifier on this platform, raises `CustodyViolationError` (fail closed: the
    whole scan aborts, never a per-file read error). `expected_root` (the caller's already
    validated root) must equal both the re-resolved root and its opened handle EXACTLY
    (case-preserving string equality), so the scan can never switch to a redirected root.
    Each file handle's canonical name must also equal its enumerated path exactly (extended-length
    prefixes stripped, case preserved), so an in-root retarget to a different file is refused.
    That is pathname equality only: the root directory handle closes before traversal, so it does
    not detect an ordinary directory replaced in place under the exact same name.

    `skip_unchanged_sha256` (source_id -> full-file sha256 hex) streams those files through
    SHA-256 instead of holding their bytes: an exact match is listed in `unchanged` (no bytes),
    anything else is classified exactly as an ordinary read.

    `include_containers` (default False: the legacy text-only policy) admits `.pdf` / `.docx` / `.xlsx`
    files (`container_kind`) as container sources: their raw bytes are returned in `sources`
    unclassified (callers extract them), capped by the pinned `extract.MAX_CONTAINER_BYTES` instead
    of `max_file_bytes` on both the streamed-digest and the full-read path. With `defer_containers` an
    admitted container is verified and sized but not read: its id is listed in `deferred`, and
    `iter_scan_sources` yields its bytes one file at a time, so a large library is never resident at once.
    (A container named in `skip_unchanged_sha256` is still digested here.)

    Name-based exclusions are decided before an entry is opened, and excluded entries appear in no
    result list or counter (so a sync retires them if they were indexed): `ignore_dirs`, credential
    file names (`ignore_secrets`, see `_is_secret_file_name`), `exclude_globs`
    (`compile_exclude_globs`; ValueError if malformed) and, with `respect_gitignore`, the
    `.gitignore` of the root and of every directory entered (`parse_gitignore` documents the
    supported subset; no version-control tool is run). A `!` rule never re-includes anything the
    first three exclude, nor a file whose parent directory is excluded. Each `.gitignore` is read
    through a verified handle before its directory's entries are considered; one that is linked,
    unreadable, over 1 MiB, wrongly encoded or malformed raises `IgnorePolicyError` (the scan aborts).

    `policy_root` (an ancestor of `root`, default `root` itself) scans a subtree as part of a larger
    corpus: patterns are relative to it, the `.gitignore` files from it down to `root` apply, and an
    excluded `root` yields an empty scan. Source ids stay relative to `root`.

    `scan_stats` (optional, diagnostic only) is filled with `oversized` and `binary` exclusion
    counts and `excluded_by_ext` (lowercased extension -> count over every excluded file, `""` for
    none), plus `excluded_containers` (only when non-empty: canonical absolute path -> source_id of
    every excluded `.pdf` / `.docx` / `.xlsx`, so callers can dedupe overlapping scans and drop withheld paths);
    it never changes what is scanned or excluded. Its counters are per scan: callers merging scans
    dedupe them by `DirectoryScan.excluded_records`.
    """
    root_p = Path(root).resolve()
    reject_protected_eval_path(root_p, "corpus root")
    if not root_p.exists():
        raise FileNotFoundError(f"corpus root {root_p} does not exist")
    if not root_p.is_dir():
        raise NotADirectoryError(f"corpus root {root_p} is not a directory")
    excludes = tuple(Path(e).resolve() for e in exclude_paths)
    policy_p = root_p if policy_root is None else Path(policy_root).resolve()
    if not _within(root_p, policy_p):
        raise ValueError(f"corpus root {root_p} is outside its policy root {policy_p}")
    policy = _ScanPolicy(
        policy_p, ignore_dirs=ignore_dirs, exclude_paths=excludes, exclude_globs=exclude_globs,
        respect_gitignore=respect_gitignore, ignore_secrets=ignore_secrets,
    )
    prefix = _norm_compare_path(root_p).relative_to(_norm_compare_path(policy_p)).parts
    for ex in excludes:
        if _within(root_p, ex):
            raise ValueError(f"corpus root {root_p} is inside excluded path {ex}")
    # Exact-case comparisons with Windows extended-length prefixes stripped: a valid extended-length
    # (`\\?\`) spelling of the same root is never spuriously rejected, and case is never folded.
    canon_root = _canonical_compare_str(root_p)
    canon_expected = None if expected_root is None else _canonical_compare_str(expected_root)
    if canon_expected is not None and canon_root != canon_expected:
        raise CustodyViolationError(f"corpus root resolves to {root_p}, not the validated {expected_root}")
    try:
        actual_root = _canonical_dir_path(root_p)
    except OSError as exc:
        raise CustodyViolationError(f"corpus root handle unverifiable: {exc}") from exc
    if (
        _canonical_compare_str(actual_root) != canon_root or any(_within(actual_root, ex) for ex in excludes)
        or (canon_expected is not None and _canonical_compare_str(actual_root) != canon_expected)
    ):
        raise CustodyViolationError(f"corpus root handle resolves to {actual_root}, not {root_p}")
    sources: list[tuple[str, bytes]] = []
    empty: list[str] = []
    excluded: list[str] = []
    errors: list[tuple[str, str]] = []
    unchanged: list[str] = []
    skip_sha = dict(skip_unchanged_sha256 or {})
    n_oversized = n_binary = 0
    by_ext: dict[str, int] = {}
    excluded_containers: dict[str, str] = {}
    excluded_records: dict[str, tuple[str, str]] = {}

    deferred: list[str] = []

    def on_error(exc: OSError, path: Path) -> None:
        """Transient errors are recorded so a sync protects active sources there instead of dropping them."""
        try:
            rel = path.relative_to(root_p).as_posix()
        except ValueError:
            rel = str(path)
        errors.append((rel, str(exc)))

    for rel, fp in _walk_policy_files(policy, root_p, on_error, prefix):
        is_container = bool(include_containers) and container_kind(fp) is not None
        try:
            if is_container and defer_containers and rel not in skip_sha:
                with open_verified(fp, root_p, excludes) as (_stream, st):
                    size = st.st_size
                if 0 < size <= _MAX_CONTAINER_BYTES:
                    deferred.append(rel)
                    continue
                raw = _OVERSIZED if size else b""
            else:
                raw = _read_scanned_file(
                    fp, root_p, excludes, max_file_bytes, skip_sha.get(rel), container=is_container,
                )
        except CustodyViolationError:
            raise
        except OSError as exc:
            errors.append((rel, str(exc)))
            continue
        if raw is _UNCHANGED:
            unchanged.append(rel)
            continue
        if isinstance(raw, bytes) and raw and is_container:
            if len(raw) > _MAX_CONTAINER_BYTES:  # grew past the pinned cap after `fstat`
                raw = _OVERSIZED
        elif isinstance(raw, bytes) and raw:
            # The same classifier as `_stream_digest` (an over-cap read grew past the cap after `fstat`).
            verdict = _classify_bytes(raw, is_txt=_is_txt(fp), max_file_bytes=max_file_bytes)
            if verdict is not _TEXT:
                raw = verdict
        if raw is _BINARY or raw is _OVERSIZED:
            excluded.append(rel)
            if raw is _BINARY:
                n_binary += 1
            else:
                n_oversized += 1
            ext = fp.suffix.lower()
            by_ext[ext] = by_ext.get(ext, 0) + 1
            canon = _canonical_compare_str(fp)  # root is resolved and links are never followed
            excluded_records[canon] = ("binary" if raw is _BINARY else "oversized", ext)
            if container_kind(fp) is not None:
                excluded_containers[canon] = rel
        elif not raw:
            empty.append(rel)
        else:
            sources.append((rel, raw))
    # Code-point order of the POSIX source id: identical on every platform and filesystem.
    sources.sort(key=lambda item: item[0])
    if scan_stats is not None:
        scan_stats.update(oversized=n_oversized, binary=n_binary, excluded_by_ext=dict(sorted(by_ext.items())))
        # A reused accumulator never keeps a prior merge's dedup map (`atlas.__main__.merge_scan_stats`):
        # the counters above are this scan's alone, so stale records must not resurrect old exclusions.
        scan_stats.pop("_excluded_records", None)
        if excluded_containers:
            scan_stats["excluded_containers"] = dict(sorted(excluded_containers.items()))
        else:  # a reused dict never keeps a prior scan's exclusions
            scan_stats.pop("excluded_containers", None)
    return DirectoryScan(
        sources, sorted(empty), sorted(excluded), sorted(errors), sorted(unchanged),
        dict(sorted(excluded_records.items())), sorted(deferred),
    )


def iter_scan_sources(
    root: str | Path, scan: DirectoryScan, *, exclude_paths: Iterable[str] = (),
    keep: Callable[[str], bool] | None = None,
) -> Iterator[tuple[str, bytes]]:
    """Every source of `scan`, deferred containers included, in canonical source-id order.

    Each deferred container is read (handle-verified, size-capped) only when the iterator reaches it and is
    not retained here, so at most one is resident if the consumer drops it before asking for the next.
    `root` and `exclude_paths` must be those of the scan. One that vanished, emptied, grew past the cap or
    became unreadable since the scan raises OSError: it is never skipped as if it were absent. `keep`
    filters by source id before anything is read."""
    root_p, excludes = Path(root).resolve(), tuple(Path(e).resolve() for e in exclude_paths)
    held = dict(scan.sources)
    for sid in sorted((*held, *scan.deferred)):
        if keep is not None and not keep(sid):
            continue
        if sid in held:
            yield sid, held.pop(sid)
            continue
        raw = _read_scanned_file(root_p / sid, root_p, excludes, _MAX_CONTAINER_BYTES, container=True)
        if not isinstance(raw, bytes) or not 0 < len(raw) <= _MAX_CONTAINER_BYTES:
            raise OSError(f"{sid} changed size while the corpus was being read; scan again")
        yield sid, raw
        del raw


def unique_sources(pairs: Iterable[tuple[str, bytes]], *, what: str = "sources") -> list[tuple[str, bytes]]:
    """Collapse byte-identical repeats of a source_id; a conflicting repeat raises ValueError."""
    out: dict[str, bytes] = {}
    for sid, data in pairs:
        prev = out.get(sid)
        if prev is not None and prev != data:
            raise ValueError(f"conflicting duplicate source_id {sid!r} in {what}")
        out.setdefault(sid, data)
    return list(out.items())


def iter_directory_sources(
    root: str,
    *,
    max_file_bytes: int = 2_000_000,
    ignore_dirs: Iterable[str] = _IGNORE_DIRS,
) -> list[tuple[str, bytes]]:
    """Readable non-empty text/code files under a directory (see `scan_directory_sources`)."""
    return scan_directory_sources(root, max_file_bytes=max_file_bytes, ignore_dirs=ignore_dirs).sources
