"""Parser-free content-defined / anchored chunking for arbitrary byte/text inputs.

Zero domain regexes, zero ASTs, zero schema parsers. Operates identically across
prose, source code, personal logs, configs, and regulatory filings.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
import functools
import hashlib
import math
import os
from pathlib import Path
import re
import stat
import sys
from typing import Any, BinaryIO, Iterable, Mapping

# Lexical tokenizer versions. v1 is the frozen legacy grammar (persisted v1/v2-format snapshots and
# the HashingEncoder); v2 is the span-first numeric-aware grammar fixed per lineage on fresh builds.
TOKENIZER_VERSION_V1 = 1
TOKENIZER_VERSION_CURRENT = 2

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
    """One parser-free byte span from a source document."""

    source_id: str
    source_version: str
    byte_start: int
    byte_end: int
    sha256: str
    text: str
    line_start: int = 0  # 1-indexed inclusive line span (0 = unknown)
    line_end: int = 0


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _check_tokenizer_version(version: Any) -> int:
    """Exact int 1 or 2 (bool, float, str, None, and other ints raise ValueError)."""
    if type(version) is not int or version not in (TOKENIZER_VERSION_V1, TOKENIZER_VERSION_CURRENT):
        raise ValueError(f"unsupported tokenizer version {version!r} (expected int 1 or 2)")
    return version


def _shannon_bits(seg: str) -> float:
    n = float(len(seg))
    return -sum((cnt / n) * math.log2(cnt / n) for cnt in Counter(seg).values())


def is_secret_like(term: str, *, version: int = TOKENIZER_VERSION_V1) -> bool:
    """Credential-shaped or high-entropy: key prefixes, long hex runs, or random-looking segments.

    v2 matches credential SHAPES instead of bare prefixes (`_SECRET_PREFIX_RE_V2`: Stripe-like
    `sk|pk|rk_live_` / `_test_` + any key character, `sk-` + >= 10 chars, `api[_-]?key` only with a value), rejects card-like
    numerics (all-digit segments summing to >= 12 digits, after an optional leading `v` and trailing
    letter-led suffix) except the `_DATE_VER_RE` calendar version, dotted-quad IPv4 and ISO date-times,
    and treats a long hex run as secret only when it carries a-f letters or reaches 12 characters (so
    <= 11-digit integers stay searchable)."""
    _check_tokenizer_version(version)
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
    # An embedded ISO date-time is exempt; the rest of the term is still judged (masked to a separator).
    if "-" in low:
        low = _ISO_TS_EMBED_RE.sub("/", low)
    if _numeric_secret_v2(low):
        return True
    for seg in (s for s in _SEG_SPLIT_RE.split(low) if s):
        if not seg.isascii():  # `geschäftsführer`: its ASCII runs are judged alone (pass 1, per token)
            continue
        if len(seg) >= 8 and _HEX_RUN.fullmatch(seg) and (any(c in "abcdef" for c in seg) or len(seg) >= 12):
            return True
        if not seg.isdigit() and len(seg) >= 10 and sum(c in "aeiouy" for c in seg) < 0.2 * len(seg):
            return True
        if len(seg) >= 14 and _shannon_bits(seg) >= 3.85:
            return True
    return False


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


def scrub_secret_spans(text: str, *, version: int = TOKENIZER_VERSION_V1) -> str:
    """Remove credential-shaped spans BEFORE tokenization.

    v1: whitespace-delimited spans (punctuation-stripped) that are secret-like are dropped.
    v2: pass 0 drops `api_key = value` assignments and space-grouped card numbers, then three
    passes over the full text — (1) maximal connector-joined runs (secret path components only, in a
    `/` path) and their numeric sub-runs, (2) explicit key-prefix spans, (3) wide `[\\w.,:/+-]` spans."""
    _check_tokenizer_version(version)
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
    bare 1-digit numerals, minus the v2 stoplist and secret-like tokens."""
    _check_tokenizer_version(version)
    if version == TOKENIZER_VERSION_V1:
        return [w for w in _TOKEN_RE_V1.findall(text.lower()) if len(w) > 2 and w not in _STOPWORDS_V1]
    out: list[str] = []
    scrubbed = scrub_secret_spans(text, version=2)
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
                _span_piece_tokens_v2(scrubbed[pos:s], False, out)
            _span_piece_tokens_v2(scrubbed[max(pos, s):min(e, m_end)], True, out)
            pos = min(e, m_end)
            if e > m_end:
                break  # the date-time continues into the next span: keep the cursor on it
            j += 1
        if pos < m_end:
            _span_piece_tokens_v2(scrubbed[pos:m_end], False, out)
    return out


def _span_piece_tokens_v2(raw: str, in_ts: bool, out: list[str]) -> None:
    """Append the v2 tokens of one span piece (`in_ts` = wholly inside an ISO date-time)."""
    orig = raw.lstrip("$€£¥").strip(".,")
    # A non-ASCII letter/digit next to an ASCII digit (`12.5K` Kelvin sign, `12.5٢`) skips the span
    # whole; an ordinary non-ASCII word (`café`) keeps its ASCII word runs exactly as v1 does.
    if not orig or (
        any(not ch.isascii() and ch.isalnum() for ch in orig) and any("0" <= ch <= "9" for ch in orig)
    ):
        return
    body = orig.lower()
    if not in_ts and is_secret_like(body, version=2):
        return
    for tok in _span_tokens_v2(body):
        tok = tok.strip("_")
        if (
            (len(tok) >= 2 or (len(tok) == 1 and tok.isdigit()))
            and tok not in _STOPWORDS_V2
            and (in_ts or not is_secret_like(tok, version=2))
        ):
            out.append(tok)


def _find_split_point(data: bytes, start: int, target_end: int, min_end: int) -> int:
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
            end = _find_split_point(data, start, target_end, min_end)
            if end <= start:
                end = target_end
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
    ".blackboard",
    ".benchmarks",
    "__pycache__",
    "node_modules",
    ".venv",
    "venv",
    "data_local",
)


_WIN_EXTENDED_UNC, _WIN_EXTENDED = "\\\\?\\UNC\\", "\\\\?\\"
_FILE_READ_ATTRIBUTES, _FILE_SHARE_ALL, _OPEN_EXISTING = 0x80, 0x7, 3
_FILE_FLAG_BACKUP_SEMANTICS, _FILE_FLAG_OPEN_REPARSE_POINT = 0x02000000, 0x00200000
_FILE_ATTRIBUTE_DIRECTORY, _FILE_ATTRIBUTE_REPARSE_POINT = 0x10, 0x400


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


def _canonical_dir_path(path: str | Path) -> Path:
    """Kernel-reported canonical path of a directory opened without following a final
    symlink/junction; a reparse point or symlink at `path` is rejected (OSError)."""
    if os.name == "nt":
        import ctypes

        k32 = _kernel32()
        handle = k32.CreateFileW(str(path), _FILE_READ_ATTRIBUTES, _FILE_SHARE_ALL, None, _OPEN_EXISTING,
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
            return _win_final_path(handle)
        finally:
            k32.CloseHandle(handle)
    flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_CLOEXEC", 0)
    fd = os.open(path, flags)
    try:
        return _canonical_handle_path(fd)
    finally:
        os.close(fd)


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
_STREAM_CHUNK = 65_536
_BINARY_PROBE_BYTES = 4096


def _verify_scanned_handle(actual: Path, path: Path, root: Path, excludes: tuple[Path, ...]) -> None:
    """Custody of one opened scanner handle: strictly inside `root`, outside every exclude, and
    canonically the EXACT enumerated `path` (case-preserving), so an in-root retarget to another
    file is refused too. Raises `CustodyViolationError`."""
    act = _canonical_compare_str(actual)
    if act == _canonical_compare_str(root) or not _within(actual, root) or any(_within(actual, e) for e in excludes):
        raise CustodyViolationError("opened handle resolves outside the corpus root or into an excluded path")
    if act != _canonical_compare_str(path):
        raise CustodyViolationError(f"opened handle resolves to {actual}, not the enumerated path {path}")


def _stream_digest(stream: BinaryIO, max_file_bytes: int) -> tuple[str, int] | None:
    """(sha256 hex, byte length) of `stream` from offset 0 in 64 KB chunks (no resident copy);
    None for a policy exclusion: NUL in the first 4 KB (binary) or more than `max_file_bytes`."""
    stream.seek(0)
    hasher, total, probed = hashlib.sha256(), 0, 0
    while True:
        chunk = stream.read(_STREAM_CHUNK)
        if not chunk:
            return hasher.hexdigest(), total
        if probed < _BINARY_PROBE_BYTES:
            head = chunk[:_BINARY_PROBE_BYTES - probed]
            if b"\x00" in head:
                return None
            probed += len(head)
        total += len(chunk)
        if total > max_file_bytes:
            return None
        hasher.update(chunk)


def _read_scanned_file(
    path: Path, root: Path, excludes: tuple[Path, ...], max_file_bytes: int,
    expected_sha256: str | None = None,
) -> bytes | None | object:
    """Handle-bound scanner read: None = oversized (policy exclusion, never read); OSError for a
    non-regular file; `CustodyViolationError` when the opened handle is not strictly inside
    `root`, outside every exclude, and exactly the enumerated `path`, or cannot be verified.

    With `expected_sha256`, the file is first streamed through SHA-256 (nothing resident): a
    match returns `_UNCHANGED`; binary / oversized returns None; 0 bytes returns b"". On a
    mismatch the SAME descriptor is rewound, its handle re-verified, and the bytes re-read
    (bounded) must reproduce the streamed length and digest; a concurrent mutation gets one
    retry, then raises OSError (a transient read error, never a deletion)."""
    stream, st, actual = _open_handle_bound(path)
    with stream:
        _verify_scanned_handle(actual, path, root, excludes)
        if st.st_size > max_file_bytes:
            return None

        def recheck_handle() -> None:  # the handle may be renamed/moved at any point while open
            try:
                again = _canonical_handle_path(stream.fileno())
            except OSError as exc:
                raise CustodyViolationError(f"handle-bound verification unavailable for {path}: {exc}") from exc
            _verify_scanned_handle(again, path, root, excludes)

        if expected_sha256 is None:
            raw = stream.read(max_file_bytes + 1)
            recheck_handle()
            return raw

        # Every verdict (binary/oversized, empty, unchanged, raw bytes) is accepted only after the
        # handle is re-verified as the enumerated path, so a moved file never retires its path.
        for _attempt in (0, 1):
            if _attempt:
                recheck_handle()
            probe = _stream_digest(stream, max_file_bytes)
            recheck_handle()
            if probe is None:
                return None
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


@dataclass(frozen=True)
class DirectoryScan:
    """One directory scan, separated so callers never mistake a read error for a deletion.

    sources: authorized readable non-empty files; empty: authorized readable 0-byte files
    (bytes actually read); excluded: policy-excluded files (oversized / binary) that must be
    retired if previously active; errors: transient (source_id, message) read failures;
    unchanged: files whose streamed SHA-256 equals the caller's `skip_unchanged_sha256` digest
    (still present and authorized, but no bytes held).
    """

    sources: list[tuple[str, bytes]]
    empty: list[str]
    excluded: list[str]
    errors: list[tuple[str, str]]
    unchanged: list[str] = field(default_factory=list)


def scan_directory_sources(
    root: str,
    *,
    max_file_bytes: int = 2_000_000,
    ignore_dirs: Iterable[str] = _IGNORE_DIRS,
    exclude_paths: Iterable[str] = (),
    expected_root: str | Path | None = None,
    skip_unchanged_sha256: Mapping[str, str] | None = None,
) -> DirectoryScan:
    """The ONE canonical corpus scanner (text/code files, no domain filters).

    Fails closed on a missing root (`FileNotFoundError`) or a non-directory root
    (`NotADirectoryError`), so a typo can never be mistaken for "every file was deleted".
    Never follows symlinks or Windows junctions (files or directories) nor anything resolving
    outside the root, prunes `ignore_dirs` names and the
    absolute `exclude_paths` subtrees BEFORE reading any byte, and classifies every other
    regular file as a source, an observed empty file, a policy exclusion (oversized /
    binary: NUL in the first 4 KB), or a transient read error.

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
    """
    root_p = Path(root).resolve()
    if not root_p.exists():
        raise FileNotFoundError(f"corpus root {root_p} does not exist")
    if not root_p.is_dir():
        raise NotADirectoryError(f"corpus root {root_p} is not a directory")
    skip = set(ignore_dirs)
    excludes = tuple(Path(e).resolve() for e in exclude_paths)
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

    def outside_or_link(cand: Path) -> bool:
        """Symlink, Windows junction, or anything resolving outside the root (fail closed).

        Transient OS errors during `resolve()` are recorded in `errors` so `--sync` protects
        any active sources under `cand` instead of silently dropping the subtree as deleted.
        """
        if _is_link_or_junction(cand):
            return True
        try:
            return not _within(cand.resolve(), root_p)
        except OSError as exc:
            try:
                rel = cand.relative_to(root_p).as_posix()
            except ValueError:
                rel = str(cand)
            errors.append((rel, str(exc)))
            return True
        except (RuntimeError, ValueError):
            return True

    def on_error(exc: OSError) -> None:
        name = getattr(exc, "filename", None)
        try:
            rel = Path(name).resolve().relative_to(root_p).as_posix() if name else "."
        except ValueError:
            rel = str(name)
        errors.append((rel, str(exc)))

    for dirpath, dirnames, filenames in os.walk(root_p, onerror=on_error, followlinks=False):
        cur = Path(dirpath)
        kept = []
        for d in sorted(dirnames):
            cand = cur / d
            if d in skip or outside_or_link(cand):
                continue
            if excludes and any(_within(cand, ex) for ex in excludes):
                continue
            kept.append(d)
        dirnames[:] = kept
        for fn in sorted(filenames):
            fp = cur / fn
            if outside_or_link(fp) or not fp.is_file():
                continue
            rel = fp.relative_to(root_p).as_posix()
            try:
                raw = _read_scanned_file(fp, root_p, excludes, max_file_bytes, skip_sha.get(rel))
            except CustodyViolationError:
                raise
            except OSError as exc:
                errors.append((rel, str(exc)))
                continue
            if raw is _UNCHANGED:
                unchanged.append(rel)
            elif raw is None:
                excluded.append(rel)
            elif not raw:
                empty.append(rel)
            elif len(raw) > max_file_bytes or b"\x00" in raw[:4096]:  # grew past the cap / obvious binary
                excluded.append(rel)
            else:
                sources.append((rel, raw))
    # Same deterministic order as a sorted recursive glob (platform path ordering).
    sources.sort(key=lambda item: Path(item[0]))
    return DirectoryScan(
        sources, sorted(empty, key=Path), sorted(excluded, key=Path), errors, sorted(unchanged, key=Path),
    )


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
