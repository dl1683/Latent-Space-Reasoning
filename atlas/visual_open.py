"""Bounded, secret-checked pictures of standalone images, PDF pages and short parts of videos, and live checks of PDF notes and links.

Every size limit is checked before the memory it limits is allocated: an image's dimensions come from its own header
bytes, a page's from the exact integer box it would render to. A picture is refused when the document's text holds a
credential there, and by default also when it shows pixels that nothing has inspected. Every refusal is a
`VisualOpenError` with a stable `reason`. Pillow and PyMuPDF load on first use.
"""
from __future__ import annotations

import contextlib
import hashlib
import io
import itertools
import math
import os
import re
import threading
from typing import Any, BinaryIO, Callable, Iterator, Mapping, NamedTuple, Sequence

from . import extract

MAX_INPUT_BYTES, MAX_HEADER_BYTES, MAX_INPUT_PIXELS = 64 * 1024 * 1024, 64 * 1024, 16_000_000
MAX_VIDEO_BYTES, VIDEO_READ_BYTES = 512 * 1024 * 1024, 1024 * 1024  # of a video, which is never held whole; the most of it read at a time
MAX_DPI, MAX_EDGE, MAX_PIXELS = 150, 2048, 3_000_000
MAX_PNG_BYTES, MAX_FRAME_BYTES = 720 * 1024, 1024 * 1024
MAX_CONCURRENT_VISUAL, SLOT_WAIT_S, MAX_FIELD_CHARS = 2, 5.0, 2000
MAX_VIDEO_RENDER_MS, MAX_TILES, TILE_SIZES = 15_000, 9, ((320, 180), (256, 144), (192, 108), (128, 72))  # sizes in the order they are tried
MAX_MASKINGS, FOOTER_H = 2, 16  # how often what could not be read in a tile is masked out, and the height of its time strip
_slots = threading.BoundedSemaphore(MAX_CONCURRENT_VISUAL)


class VisualOpenError(ValueError):
    """Fail-closed refusal; `reason` is a stable machine-readable code."""

    def __init__(self, reason: str, detail: str = ""):
        super().__init__(f"{reason}: {detail}" if detail else reason)
        self.reason = reason


def _require(ok: Any, reason: str, detail: str = "") -> None:
    if not ok:
        raise VisualOpenError(reason, detail)


def stream_digest(stream: BinaryIO, size: int, path: str | os.PathLike[str]) -> str:
    """The SHA-256 of the file at `path`, open as `stream`, that had `size` bytes when it was opened, read a part at a time and never beyond
    them. Refused as `stale_source` if by the end it has more or fewer, or `path` is another file."""
    stream = getattr(stream, "raw", stream)  # without the buffer of the file object, which reads ahead
    stream.seek(0)
    digest, left = hashlib.sha256(), size
    while left:
        part = stream.read(min(left, VIDEO_READ_BYTES))
        _require(part, "stale_source")
        digest.update(part)
        left -= len(part)
    held, named = os.fstat(stream.fileno()), os.stat(path, follow_symlinks=False)
    _require(held.st_size == named.st_size == size and held.st_ino == named.st_ino, "stale_source")
    _require(os.name == "nt" or held.st_dev == named.st_dev, "stale_source")  # Windows may number its volumes in two ways
    return digest.hexdigest()


class VisualRender(NamedTuple):
    png: bytes
    png_sha256: str
    width: int
    height: int
    effective_dpi: float | None  # None for a standalone image
    quantized: bool  # reduced to 256 colours to fit
    pixels: str  # "inspected", "uninspected" (the caller opted in) or "text_scanned" (a page that shows no image)


@contextlib.contextmanager
def visual_slot() -> Iterator[None]:
    """At most `MAX_CONCURRENT_VISUAL` renders at once; one that waits too long is refused, not queued."""
    _require(_slots.acquire(timeout=SLOT_WAIT_S), "visual_busy", "retry shortly")
    try:
        yield
    finally:
        _slots.release()


# ---------------------------------------------------------------------- secrets
# What a page or picture shows and `_open_guard`, which reads files line by line, does not look for. A value has a digit
# and no spaces, so that a legend (`Key: growth`) or a sentence that breaks after `token:` is no credential.
_KEY = rb"(?:(?:api|secret|access|private|signing|auth)[_-]?key|passw(?:or)?d|passphrase|passcode|pwd)"
_VALUE = rb"(?!<|\$\{|https?://)(?=[^\s\"',;0-9]{0,256}[0-9])[^\s\"',;]"
_SHOWN_CREDENTIAL = re.compile(
    rb"(?<![A-Za-z0-9])(?:" + _KEY + rb"(?:[_-][\w-]{0,64})?|secret|credential|token)[\"']?[ \t]{0,64}[=:]\s{0,64}[\"']?" + _VALUE + rb"{8,}"
    rb"|^[ \t]{0,64}" + _KEY + rb"[ \t]{0,64}\r?\n\s{0,64}" + _VALUE + rb"{8,}[ \t]*\r?$"  # each on a line of its own
    rb"|(?<![\w-])key[\"']?[ \t]{0,64}[=:][ \t]{0,64}[\"']?(?!\S{0,64}[(\[{])" + _VALUE + rb"{10,}"
    rb"|-----END [A-Z ]{0,64}PRIVATE KEY-----", re.IGNORECASE | re.MULTILINE)
_MIXED_NUMBER = re.compile(rb"(?<![\w/.-])[0-9]+(?:[/.-][0-9]+){2,18}(?![\w/-])")
_GAP = rb"(?:[ \t/.-]{1,3}|[ \t]*\r?\n(?:[ \t]*\r?\n)?[ \t]*)"  # a line break, or the blank line that joins two pages
_GROUPED_CARD = re.compile(rb"(?<![\w.])(?=([0-9]{4}(?:(?:" + _GAP + rb"[0-9]{4}){3}|" + _GAP + rb"[0-9]{6}" + _GAP + rb"[0-9]{5})(?!\w)))")


def secret_spans(raw: bytes) -> tuple[tuple[int, int], ...]:
    """Byte ranges of `raw`, one whole logical document, that must not be shown: what `_open_guard` finds, a labelled
    credential whose value is on the next line or page, the end of a private key whose first line was misread, and a card
    number with mixed separators or one line or page break in it. A search that fails gives all of `raw`."""
    from . import _open_guard, chunk

    try:
        spans = [*_open_guard.scan_secret_byte_intervals(raw), *(m.span() for m in _SHOWN_CREDENTIAL.finditer(raw))]
        card = lambda text: chunk._path_compact_pan_v3(re.sub(rb"\D", b"", text).decode())
        spans += [m.span() for m in _MIXED_NUMBER.finditer(raw) if card(m[0])]
        for m in _GROUPED_CARD.finditer(raw):
            breaks, groups = len(re.findall(rb"\r?\n(?:[ \t]*\r?\n)?", m[1])), re.findall("[0-9]+", m[1].decode())
            if breaks == 1 and chunk._has_luhn_card_v3(groups) or not breaks and card(m[1]):
                spans.append(m.span(1))
        return _open_guard._coalesce(spans)
    except Exception:  # noqa: BLE001 - what was not searched to its end is not shown
        return ((0, len(raw)),) if raw else ()


def redact_visual_text(text: str) -> tuple[str, int]:
    """`text` with every secret range blanked, and how many there were. Give it the whole text, before any cut."""
    raw, hits = text.encode("utf-8", "replace"), 0
    while spans := secret_spans(raw):  # blanking one range can expose another
        clean = bytearray(raw)
        for a, b in spans:
            clean[a:b] = b" " * (b - a)
        if clean == raw:
            break
        raw, hits = bytes(clean), hits + len(spans)
    return raw.decode("utf-8"), hits


def _check_source(source_id: str) -> None:
    from .chunk import standalone_file_excluded
    from .snapshot import is_withheld_path

    _require(not is_withheld_path(source_id) and not standalone_file_excluded(source_id), "secret_refused",
             "the file name looks like a credential")


def _check_pixels(inspection: str | None, full_page_inspected: bool, allow_uninspected_visual: bool) -> str:
    """Whether pixels may be shown, given what `MediaObservationStore.pixel_inspection` says of them. `clean` counts only
    if the whole picture was read; `secret` counts always, and no consent overrides it."""
    _require(inspection in (None, "clean", "secret"), "invalid_inspection")
    _require(inspection != "secret", "secret_refused", "text recognized in the picture looks like a credential")
    inspected = inspection == "clean" and full_page_inspected is True
    _require(inspected or allow_uninspected_visual is True, "visual_uninspected_pixels", "text recognition has not checked "
             "all of this picture for credentials; allow_uninspected_visual=true shows it anyway")
    return "inspected" if inspected else "uninspected"


# ---------------------------------------------------------------------- standalone images
def image_header_size(fh: BinaryIO, byte_len: int) -> tuple[str, int, int]:
    """`(format, width, height)` of a PNG, JPEG or WebP file from at most 64 KiB of header bytes. No decoder runs."""
    _require(byte_len <= MAX_INPUT_BYTES, "visual_input_too_large", "file is over 64 MiB")
    budget = MAX_HEADER_BYTES

    def take(n: int, skip: int = 0) -> bytes:
        nonlocal budget
        budget -= n
        fh.seek(skip, io.SEEK_CUR)
        data = fh.read(n) if budget >= 0 else b""
        _require(len(data) == n, "visual_input_malformed", "no image size in the header")
        return data

    number = int.from_bytes
    fh.seek(0)
    head = take(12)
    if head == b"\x89PNG\r\n\x1a\n\x00\x00\x00\x0d":
        head = take(12)
        _require(head[:4] == b"IHDR", "visual_input_malformed", "PNG without IHDR")
        kind, width, height = "PNG", number(head[4:8], "big"), number(head[8:12], "big")
    elif head[:3] == b"\xff\xd8\xff":
        kind = "JPEG"
        fh.seek(2)
        while True:
            _require(take(1) == b"\xff", "visual_input_malformed", "JPEG marker expected")
            while (marker := take(1)[0]) == 0xFF:
                pass  # fill bytes
            if marker == 0x01 or 0xD0 <= marker <= 0xD7:
                continue  # carries no length
            length = number(take(2), "big")
            _require(length >= 2 and marker not in (0x00, 0xD8, 0xD9, 0xDA), "visual_input_malformed", "JPEG without SOF")
            if 0xC0 <= marker <= 0xCF and marker not in (0xC4, 0xC8, 0xCC):
                frame = take(5)
                height, width = number(frame[1:3], "big"), number(frame[3:5], "big")
                break
            fh.seek(length - 2, io.SEEK_CUR)
    elif head[:4] == b"RIFF" and head[8:] == b"WEBP":
        kind, chunk = "WEBP", take(8)[:4]
        if chunk == b"VP8 ":
            data = take(10)
            _require(data[3:6] == b"\x9d\x01\x2a", "visual_input_malformed", "bad VP8 frame")
            width, height = (number(data[i:i + 2], "little") & 0x3FFF for i in (6, 8))
        elif chunk == b"VP8L":
            data = take(5)
            _require(data[0] == 0x2F, "visual_input_malformed", "bad VP8L frame")
            bits = number(data[1:], "little")
            width, height = (bits & 0x3FFF) + 1, (bits >> 14 & 0x3FFF) + 1
        else:
            _require(chunk == b"VP8X", "visual_input_malformed", "unknown WebP chunk")
            data = take(10)
            width, height = number(data[4:7], "little") + 1, number(data[7:10], "little") + 1
    else:
        raise VisualOpenError("visual_unsupported_type", "not a PNG, JPEG or WebP file")
    _require(width > 0 and height > 0 and width * height <= MAX_INPUT_PIXELS, "visual_input_too_large",
             f"{width}x{height} pixels")
    return kind, width, height


def load_bounded_image(fh: BinaryIO, byte_len: int, raw_sha256: str) -> Any:
    """The first frame of an image file as an RGB Pillow image within the serving limits, upright and over white.
    `fh` is read whole only after its size and header passed, and must still hash to `raw_sha256`."""
    kind, width, height = image_header_size(fh, byte_len)
    fh.seek(0)
    raw = fh.read(MAX_INPUT_BYTES + 1)
    _require(len(raw) <= MAX_INPUT_BYTES, "visual_input_too_large", "file is over 64 MiB")
    _require(hashlib.sha256(raw).hexdigest() == raw_sha256, "stale_source", "the file changed")
    from PIL import Image

    Image.MAX_IMAGE_PIXELS = MAX_INPUT_PIXELS
    try:
        with Image.open(io.BytesIO(raw), formats=(kind,)) as im:
            _require(im.width * im.height <= MAX_INPUT_PIXELS, "visual_input_too_large", f"{im.width}x{im.height} pixels")
            _require(im.size == (width, height), "visual_input_malformed", "the header and the decoder disagree on the size")
            turn = None
            with contextlib.suppress(Exception):  # damaged metadata does not make the pixels unreadable
                turn = {2: 0, 3: 3, 4: 1, 5: 5, 6: 4, 7: 6, 8: 2}.get(im.getexif().get(0x0112))  # -> Image.Transpose
            if im.mode.startswith("I"):  # 16 bits per pixel: scaled to 8, where a plain conversion would clip
                im = im.convert("I").point(lambda v: v * (1 / 256)).convert("L")
            im = im.convert("RGBA" if im.has_transparency_data else "RGB")
        scale = min(1.0, MAX_EDGE / max(im.size), math.sqrt(MAX_PIXELS / (width * height)))
        if scale < 1.0:
            im = im.resize([max(1, int(n * scale)) for n in im.size], Image.Resampling.LANCZOS, reducing_gap=3.0)
        if im.mode == "RGBA":  # colours under transparent pixels stay hidden
            im = Image.alpha_composite(Image.new("RGBA", im.size, "white"), im).convert("RGB")
        im = im if turn is None else im.transpose(Image.Transpose(turn))
        im.info = {}  # no metadata of the file reaches the picture that is served
        return im
    except Image.DecompressionBombError:
        raise VisualOpenError("visual_input_too_large", "decompression bomb") from None
    except VisualOpenError:
        raise
    except Exception as exc:  # whatever a decoder raises on hostile bytes
        raise VisualOpenError("visual_input_malformed", type(exc).__name__) from exc


def _png(im: Any, quantized: bool) -> bytes | None:
    """An RGB image in full colour or by one fixed reduction to 256 colours; None if it is too large."""
    from PIL import Image

    if quantized:
        im = im.quantize(256, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE)
    out = io.BytesIO()
    im.save(out, "PNG", optimize=False, compress_level=6)
    return out.getvalue() if out.tell() <= MAX_PNG_BYTES else None


def _encode_png(im: Any) -> tuple[bytes, bool]:
    """`(png, quantized)` of an RGB image: full colour if it fits."""
    for quantized in (False, True):
        if (png := _png(im, quantized)) is not None:
            return png, quantized
    raise VisualOpenError("visual_payload_too_large", "the picture does not compress to 720 KiB")


def _rendered(im: Any, effective_dpi: float | None, pixels: str) -> VisualRender:
    png, quantized = _encode_png(im)
    return VisualRender(png, hashlib.sha256(png).hexdigest(), im.width, im.height, effective_dpi, quantized, pixels)


@visual_slot()
def render_image(source_id: str, fh: BinaryIO, byte_len: int, *, raw_sha256: str, inspection: str | None = None,
                 full_page_inspected: bool = False, allow_uninspected_visual: bool = False) -> VisualRender:
    """A standalone image as a bounded PNG. `fh` is an open, already verified handle on the file, `byte_len` its size."""
    _require(byte_len <= MAX_INPUT_BYTES, "visual_input_too_large", "file is over 64 MiB")
    _check_source(source_id)
    pixels = _check_pixels(inspection, full_page_inspected, allow_uninspected_visual)
    return _rendered(load_bounded_image(fh, byte_len, raw_sha256), None, pixels)


# ---------------------------------------------------------------------- parts of videos
class ContactSheet(NamedTuple):
    picture: VisualRender
    layout: tuple[int, int]  # rows, columns
    frame_ms: tuple[int, ...]  # when each picture is shown, in the order of the tiles
    tile_sha256: tuple[str, ...]  # of the pixels of each tile exactly as they are served
    redacted: tuple[int, ...] = ()  # those of `frame_ms` in whose tiles something was blacked out


def check_video_interval(start_ms: int, end_ms: int, duration_ms: int) -> None:
    _require(0 <= start_ms < end_ms <= duration_ms, "invalid_interval", f"the video is {duration_ms} ms long")
    _require(end_ms - start_ms <= MAX_VIDEO_RENDER_MS, "visual_interval_too_long", f"at most {MAX_VIDEO_RENDER_MS} ms can be shown at once")


def video_clock(ms: int) -> str:
    """To the millisecond, so that no two pictures of a sheet say the same."""
    return f"{ms // 60_000}:{ms // 1000 % 60:02d}.{ms % 1000:03d}"


def tile_sizes_for(columns: int, base: Sequence[tuple[int, int]] | None = None) -> tuple[tuple[int, int], ...]:
    return tuple((w * 3 // columns, h * 3 // columns) for w, h in (TILE_SIZES if base is None else base))


def _draw_sheet(frames: Sequence[tuple[int, Any]], size: tuple[int, int], columns: int) -> Any:
    from PIL import Image, ImageDraw, ImageFont

    width, height = size
    _require(width > 0 and height > FOOTER_H, "visual_input_malformed", "tile size")
    frame_h = height - FOOTER_H
    sheet = Image.new("RGB", (columns * width, -(-len(frames) // columns) * height))
    font = ImageFont.load_default(11)
    for n, (ms, frame) in enumerate(frames):
        scale = min(width / frame.width, frame_h / frame.height)
        shown = frame.convert("RGB").resize([max(1, min(edge, round(of * scale))) for of, edge in zip(frame.size, (width, frame_h))],
                                            Image.Resampling.LANCZOS)
        left, top = n % columns * width, n // columns * height
        sheet.paste(shown, (left + (width - shown.width) // 2, top + (frame_h - shown.height) // 2))
        bar = Image.new("RGB", (width, FOOTER_H))
        end_ms = frame.info.get("end_ms") if isinstance(getattr(frame, "info", None), dict) else None
        label = f"{video_clock(ms)}-{video_clock(end_ms)}" if type(end_ms) is int and end_ms > ms else video_clock(ms)
        ImageDraw.Draw(bar).text((4, FOOTER_H // 2), label, font=font, anchor="lm", fill="white")
        sheet.paste(bar, (left, top + frame_h))
    return sheet


class Unread(NamedTuple):
    """Said of a tile of which all was looked at, but in some places, `(left, top, right, bottom)` in its pixels, nothing sure was read."""
    places: tuple[tuple[int, int, int, int], ...]
    keep: tuple[tuple[int, int, int, int], ...] = ()


def _mask_out(sheet: Any, corner: tuple[int, int], size: tuple[int, int], unread: Unread) -> None:
    import numpy as np
    from PIL import ImageDraw

    (left, top), (width, height), draw = corner, size, ImageDraw.Draw(sheet)
    frame_arr = np.asarray(sheet.crop((left, top, left + width, top + height)))
    for a, b, c, d in unread.places:
        _require(0 <= a <= c <= width and 0 <= b <= d <= height and a < width and b < height, "invalid_inspection", "a place outside its tile")
        a, b, c, d = math.floor(a), math.floor(b), min(width - 1, math.ceil(c)), min(height - 1, math.ceil(d))
        bw, bh = c - a + 1, d - b + 1
        py = min(5, max(3, math.ceil(0.20 * bh)))
        px = min(24, max(4, 3 * bh)) if bw > 2 * bh else min(6, max(3, math.ceil(0.20 * bh)))
        x0, y0 = max(0, a - px), max(0, b - py)
        x1, y1 = min(width - 1, c + px), min(height - 1, d + py)
        for ca, cb, cc, cd in unread.keep:
            if cc >= a and ca <= c:
                if cb < b and cd < d:
                    y0 = max(y0, min(b, cd + 2))
                if cd > d and cb > b:
                    y1 = min(y1, max(d, cb - 2))
            if cd >= b and cb <= d:
                if ca < a and cc < c:
                    x0 = max(x0, min(a, cc + 2))
                if cc > c and ca > a:
                    x1 = min(x1, max(c, ca - 2))
        oy0, oy1, ox0, ox1 = max(0, y0 - 2), min(height, y1 + 3), max(0, x0 - 2), min(width, x1 + 3)
        mask = np.ones((oy1 - oy0, ox1 - ox0), dtype=bool)
        mask[y0 - oy0:y1 + 1 - oy0, x0 - ox0:x1 + 1 - ox0] = False
        ring = frame_arr[oy0:oy1, ox0:ox1][mask]
        fill = tuple(int(v) for v in np.median(ring, axis=0)) if ring.size else (0, 0, 0)
        draw.rectangle((left + x0, top + y0, left + x1, top + y1), fill=fill)


def render_video_contact_sheet(source_id: str, frames: list[tuple[int, Any]], start_ms: int, end_ms: int,
                               inspect: Callable[[Sequence[str], Sequence[Any]], Sequence[str | Unread | None]], *,
                               allow_uninspected_visual: bool = False) -> ContactSheet:
    """Up to `MAX_TILES` pictures of a video, `(ms, RGB image)` in the order of their time and all of them within `[start_ms, end_ms)`, as one
    PNG on which each says when it is shown. Smaller tiles are tried before fewer colours. `inspect` is given the digest and the picture of
    every tile, both exactly as they would be served, and says of each `clean`, `secret`, `Unread` or None if not all of it was read. One secret refuses all, whatever is allowed.
    What is `Unread` is masked out for good and all tiles are inspected again as they are then, up to `MAX_MASKINGS` times. One tile that was not read needs
    `allow_uninspected_visual`: no other tile, nor any other picture of the video, can speak for it. `frames` is emptied once they are drawn."""
    from PIL import Image

    _check_source(source_id)
    check_video_interval(start_ms, end_ms, end_ms)
    times = [ms for ms, _ in frames]
    _require(frames, "visual_no_frames", "no picture begins to be shown in this part of the video")
    _require(len(frames) <= MAX_TILES and times == sorted(set(times)) and start_ms <= times[0] and times[-1] < end_ms, "invalid_interval",
             "the pictures are not of this part")
    columns = math.ceil(math.sqrt(len(frames)))
    for quantized, size in itertools.product((False, True), tile_sizes_for(columns)):
        sheet = _draw_sheet(frames, size, columns)
        if (png := _png(sheet, quantized)) is not None:
            break
    else:
        raise VisualOpenError("visual_payload_too_large", "the pictures do not compress to 720 KiB")
    frames.clear()  # text recognition needs the room
    width, height = size
    frame_size = width, height - FOOTER_H
    corners, redacted = [(n % columns * width, n // columns * height) for n in range(len(times))], set()
    for left_over in range(MAX_MASKINGS, -1, -1):
        sheet = Image.open(io.BytesIO(png)).convert("RGB")  # what is served, which need not be what was drawn
        shown = [sheet.crop((left, top, left + frame_size[0], top + frame_size[1])) for left, top in corners]
        tiles = [hashlib.sha256(b"%dx%d:" % frame_size + tile.tobytes()).hexdigest() for tile in shown]
        verdicts = list(inspect(tiles, shown))
        _require(len(verdicts) == len(tiles), "invalid_inspection")
        _require("secret" not in verdicts, "secret_refused", "text recognized in the picture looks like a credential")
        unread = {n: v for n, v in enumerate(verdicts) if isinstance(v, Unread)}
        if not unread or not left_over or None in verdicts and allow_uninspected_visual is not True:  # done, or it cannot be shown anyway
            break
        for n, item in unread.items():
            _mask_out(sheet, corners[n], frame_size, item)
        redacted |= unread.keys()
        if (png := _png(sheet, quantized)) is None:
            quantized, png = True, _png(sheet, True)
            _require(png is not None, "visual_payload_too_large", "the pictures do not compress to 720 KiB")
    told = {_check_pixels(None if isinstance(v, Unread) else v, True, allow_uninspected_visual) for v in verdicts}
    picture = VisualRender(png, hashlib.sha256(png).hexdigest(), sheet.width, sheet.height, None, quantized,
                           "inspected" if told == {"inspected"} else "uninspected")
    return ContactSheet(picture, (-(-len(times) // columns), columns), tuple(times), tuple(tiles), tuple(times[n] for n in sorted(redacted)))


# ---------------------------------------------------------------------- PDF pages: only ever on the PyMuPDF thread
class PdfTextScan(NamedTuple):
    """What the text of one exact PDF says about showing its pages. Small, so a caller can keep it for the next page."""
    raw_sha256: str
    secret_pages: frozenset[int]
    textless_pages: frozenset[int]


def scan_pdf_text(raw: bytes) -> PdfTextScan:
    """Scan all text of a PDF as one document, so that a credential that runs over a page break counts for both pages."""
    from .chunk import derived_logical_document

    try:
        found = extract.extract_pdf(raw)
    except (extract.ContainerExtractionError, extract.ExtractorUnavailableError) as exc:
        raise VisualOpenError("visual_input_malformed", exc.reason) from exc
    text, offsets = derived_logical_document(found.segments)
    spans, secret, shown = secret_spans(text), set(), set()
    for segment, start in zip(found.segments, offsets):
        page, end = extract.parse_locator(segment.locator)[1], start + len(segment.utf8_bytes)
        shown.add(page)
        if any(a < end and b > start for a, b in spans):
            secret.add(page)
    return PdfTextScan(found.file_sha256, frozenset(secret), frozenset(set(range(found.total_pages)) - shown))


def fit_page_scale(rect: Any, dpi: int) -> tuple[float, int, int]:
    """`(scale, width, height)` for a page box: `dpi`, lowered until the exact integer pixel box is within both limits."""
    _require(type(dpi) is int and 0 < dpi <= MAX_DPI, "visual_dpi_refused", f"dpi must be 1 to {MAX_DPI}")
    _require(all(map(math.isfinite, rect)) and rect.width > 0 and rect.height > 0, "visual_input_malformed", "page size")
    fitz, scale = extract._load_fitz(), dpi / 72.0
    for _ in range(64):
        box = (rect * fitz.Matrix(scale, scale)).irect
        longest, area = max(box.width, box.height), box.width * box.height
        if longest <= MAX_EDGE and area <= MAX_PIXELS:
            _require(box.width > 0 and box.height > 0, "visual_input_malformed", "page size")
            return scale, box.width, box.height
        scale *= min(MAX_EDGE / longest, math.sqrt(MAX_PIXELS / max(1, area))) * 0.995
    raise VisualOpenError("visual_input_too_large", "page size")


@contextlib.contextmanager
def _open_page(raw: bytes, page: int) -> Iterator[Any]:
    _require(type(page) is int, "visual_single_page_only", "page must be one whole number, counted from 0")
    _require(len(raw) <= MAX_INPUT_BYTES, "visual_input_too_large", "file is over 64 MiB")
    try:
        doc = extract._open_pdf(extract._load_fitz(), raw)
    except (extract.ContainerExtractionError, extract.ExtractorUnavailableError) as exc:
        raise VisualOpenError("visual_input_malformed", exc.reason) from exc
    try:
        _require(0 <= page < doc.page_count, "visual_page_out_of_range", f"the file has {doc.page_count} pages")
        yield doc.load_page(page)
    except VisualOpenError:
        raise
    except Exception as exc:  # whatever PyMuPDF raises on hostile bytes
        raise VisualOpenError("visual_input_malformed", type(exc).__name__) from exc
    finally:
        doc.close()


def _needs_pixel_inspection(page: Any, textless: bool, page_signature: str | None = None) -> bool:
    """Text alone clears only a page with no non-text marks; an unreadable display signature clears nothing."""
    if textless or page_signature == "unknown":
        return True
    try:
        return bool(page.get_images() or page.get_image_info() or page.get_xobjects() or page.get_drawings())
    except Exception:
        return True


@visual_slot()
@extract._on_pdf_worker
def render_pdf_page(source_id: str, raw: bytes, page: int, dpi: int = 120, *, raw_sha256: str,
                    scan: PdfTextScan | None = None, inspection: str | None = None, page_signature: str | None = None,
                    full_page_inspected: bool = False, allow_uninspected_visual: bool = False) -> VisualRender:
    """One PDF page (counted from 0) as a bounded PNG. `scan` is an earlier `scan_pdf_text` of the same bytes."""
    _check_source(source_id)
    with _open_page(raw, page) as shown:
        scale, width, height = fit_page_scale(shown.rect, dpi)
        _require(hashlib.sha256(raw).hexdigest() == raw_sha256, "stale_source", "the file changed")
        scan = scan or scan_pdf_text(raw)
        _require(scan.raw_sha256 == raw_sha256, "stale_source", "the text scan is of other bytes")
        _require(page not in scan.secret_pages, "secret_refused", "the page contains credential-like text")
        pictured = _needs_pixel_inspection(shown, page in scan.textless_pages, page_signature)
        if pictured or inspection == "secret":
            pixels = _check_pixels(inspection, full_page_inspected, allow_uninspected_visual)
        else:
            pixels = "text_scanned"
        fitz = extract._load_fitz()
        pix = shown.get_pixmap(matrix=fitz.Matrix(scale, scale), colorspace=fitz.csRGB, alpha=False)
        _require((pix.width, pix.height) == (width, height), "visual_input_malformed", "unexpected render size")
        from PIL import Image

        im = Image.frombytes("RGB", (width, height), pix.samples_mv, "raw", "RGB", pix.stride)
        del pix
        return _rendered(im, round(scale * 72.0, 2), pixels)


# ---------------------------------------------------------------------- notes and links, which pixels cannot prove
def semantic_value_digest(obj: Mapping[str, Any]) -> str:
    """Digest of one redacted note or link, before any of its text is cut."""
    return hashlib.sha256(extract.canonical_json(dict(obj))).hexdigest()


def pdf_semantic_objects(page: Any) -> list[dict[str, Any]]:
    """Every annotation and link of a loaded PyMuPDF page as redacted plain data, each with its `value_digest`.

    The digest is of the redacted object, so it never lets anyone test guesses of a secret. Indexing and
    `verify_pdf_semantic_objects` both use this function, so equal pages give equal digests."""
    from .media_obs import canonicalize_pdf_link, canonical_rect

    found = [{"kind": "annot", "annot_type": a.type[1], "rect": canonical_rect(a.rect),
              **{name: a.info.get(name) or "" for name in ("title", "subject", "content")}} for a in page.annots()]
    out = []
    for obj in (*found, *map(canonicalize_pdf_link, page.get_links())):
        obj = {k: redact_visual_text(v)[0] if isinstance(v, str) else v for k, v in obj.items()}
        cut = {k: v[:MAX_FIELD_CHARS] for k, v in obj.items() if isinstance(v, str) and len(v) > MAX_FIELD_CHARS}
        out.append({**obj, **cut, **({"truncated": True} if cut else {}), "value_digest": semantic_value_digest(obj)})
    return out


@extract._on_pdf_worker
def verify_pdf_semantic_objects(pdf_bytes: bytes, page_idx: int, expected_value_digest: str) -> dict[str, Any]:
    """Read the notes and links of one page again and return those with this digest. None left is a refusal.
    The caller has checked that `pdf_bytes` are the current bytes of the source."""
    with _open_page(pdf_bytes, page_idx) as page:
        matches = [obj for obj in pdf_semantic_objects(page) if obj["value_digest"] == expected_value_digest]
    _require(matches, "semantic_object_mismatch", "no note or link on this page has that value")
    return {"verified": True, "locator": f"pdf:page={page_idx}", "value_digest": expected_value_digest,
            "trust_tier": "derived_untrusted", "objects": matches}


# ---------------------------------------------------------------------- the reply
def verify_visual_frame_budget(frame_dict: Mapping[str, Any]) -> int:
    """Bytes of the actual JSON-RPC reply on the wire, newline included, or a refusal if it is over 1 MiB."""
    from ._mcp_wire import _encode_frame

    try:
        size = len(_encode_frame(frame_dict).encode("ascii")) + 1
    except (TypeError, ValueError) as exc:
        raise VisualOpenError("visual_frame_malformed", type(exc).__name__) from exc
    _require(size <= MAX_FRAME_BYTES, "visual_payload_too_large", f"the reply is {size} bytes")
    return size
