"""Reads PDF pages, images, WAV audio and video keyframes once, in a process that then exits.

Run as `python -m atlas.media_worker`: one JSON request on stdin, one JSON answer on stdout, exit code 0 for every answer.
    {"custody": {"generation": ..., "media_rev": ..., "policy_digest": ...},
     "pdf_pages": [{"source_id", "occurrence_id", "raw_sha256", "path", "pages": [0, 1], "signatures": false}],
     "images": [{"source_id", "occurrence_id", "raw_sha256", "path"}], "videos": [...],
     "audio_wavs": [{..., "start_sample": 0, "context_sample": null, "windows": 3}]}
`custody` comes back unchanged. `results` holds one entry per source with its own `status`; a source whose bytes no
longer hash to `raw_sha256` is `stale_source`. Each of its `observations` holds the keyword arguments of
`MediaObservationStore.add`. All of it is untrusted data: secrets are blanked before any text leaves, and no link is
ever followed. Text recognition runs last and stops in time to answer; what it did not reach is `deferred`.
It reads whole pages and images. Only one whose every line was read has `pixels_inspected` and `full_page_inspected`; one
with a line that was found but not read is `partial`.
An audio file is first asked for without `start_sample`: that tells where there is sound, and needs no model. Each later
request with one transcribes the next few windows, and says in `next_sample` where to go on. So nothing that goes wrong with
speech can cost what is known of the sound.
RapidOCR (as `rapidocr` or `rapidocr-onnxruntime`) and PyAV are optional: without them the status is `unavailable`.
"""
from __future__ import annotations

import os

if __name__ == "__main__":
    os.environ["OPENBLAS_NUM_THREADS"] = "1"  # unused here, and each extra thread commits tens of MiB

import hashlib
import io
import json
import math
import re
import struct
import sys
import time
import unicodedata
from importlib import import_module, metadata
from pathlib import Path
from typing import Any, Iterator, NamedTuple

import numpy as np

from . import _moonshine, extract
from .extract import canonical_json
from .media_obs import (MAX_EXCERPT_CHARS, MAX_ITEMS, MIN_LINE_SCORE, OCR_PACKAGES, TRUST_TIER, canonical_rect,
                        canonicalize_pdf_link, ocr_backend)
from .visual_open import (MAX_DPI, MAX_EDGE, MAX_INPUT_BYTES, MAX_INPUT_PIXELS, MAX_PIXELS, VisualOpenError,
                          fit_page_scale, image_header_size, load_bounded_image, pdf_semantic_objects,
                          redact_visual_text, secret_spans)

MAX_BYTES, MAX_CUSTODY_BYTES, MAX_UNITS, THREADS = 4 * 1024 * 1024, 64 * 1024, 32, 1
# The caller ends this process at 60 s and then gets nothing, so work stops earlier. A raster is started only if it would
# end by `WORK_S` at the slowest pace so far, first assumed `RASTER_S`. One dense page took 34 s on one desktop core, so
# even one that starts at the last moment, after 20 s, still ends before 60 s there.
WORK_S, RASTER_S = 45.0, 25.0
MAX_HELD_PNG_BYTES = 64 * 1024 * 1024  # rasters waiting for text recognition
MAX_TABLE_CONTENT_BYTES = 2 * 1024 * 1024  # table search time grows with the drawing commands on the page
# Form XObjects of one page: how deep they nest, how many XObjects, and how many bytes of them are read, never decoded.
MAX_XOBJ_DEPTH, MAX_XOBJ_COUNT, MAX_XOBJ_STREAM_BYTES = 16, 256, 8 * 1024 * 1024
# With MAX_UNITS these keep the answer below MAX_BYTES even if every character needs a six-byte JSON escape.
MAX_FIELD, MAX_OBJECT_BYTES = 500, 48 * 1024
MAX_KEYFRAMES, KEYFRAME_EDGE, KEYFRAME_EXCERPT = 12, 1024, 500

N_FFT, HOP, EPS, BLOCK_FRAMES = 512, 256, 1e-20, 65_536
FLATNESS_MAX, NCC_MIN, FLUX_MIN, PEAK_RATIO, PEAK_GAP_S = 0.74, 0.26, 0.02, 0.85, 0.5
MIN_FRAMES = 3  # shorter runs are chance: about 0.3% of white-noise frames pass both the flatness and coherence gates
MAX_QUERY_FRAMES = 4096
# One request transcribes up to `STT_WINDOWS` windows, and reads the one before and the one after them to find secrets that
# run across. A window ends in the longest pause of its last `STT_SEEK_S`, if there is one.
STT_WINDOW_S, STT_SEEK_S, STT_WINDOWS, STT_LEAST_S = 25.0, 2.0, 3, 0.1
SCANNED = ("ok", "no_speech")  # windows of which all that was said is known; one that gave no text for its sound is not
UNFINISHED = ("deadline", "inference_error")  # those that another try may read

TASKS = ("pdf_pages", "images", "audio_wavs", "videos")
CUSTODY = ("generation", "media_rev", "policy_digest")


class Refused(ValueError):
    """An input this worker will not process. `reason` is the status the caller sees."""

    def __init__(self, reason: str, detail: str = ""):
        super().__init__(f"{reason}: {detail}" if detail else reason)
        self.reason = reason


def extractor_spec() -> str:
    """Identifies the limits, constants and library versions behind an answer. Cheap: imports none of the libraries."""
    versions = {}
    for name in ("pymupdf", "pillow", *OCR_PACKAGES, "onnxruntime", "av"):
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = None
    limits = [MAX_INPUT_BYTES, MAX_DPI, MAX_EDGE, MAX_PIXELS, MAX_INPUT_PIXELS, MAX_TABLE_CONTENT_BYTES, MAX_EXCERPT_CHARS,
              MAX_ITEMS, MAX_FIELD, MAX_OBJECT_BYTES, MAX_KEYFRAMES, KEYFRAME_EDGE, KEYFRAME_EXCERPT, MIN_LINE_SCORE,
              MAX_XOBJ_DEPTH, MAX_XOBJ_COUNT, MAX_XOBJ_STREAM_BYTES]
    audio = [N_FFT, HOP, EPS, FLATNESS_MAX, NCC_MIN, FLUX_MIN, PEAK_RATIO, PEAK_GAP_S, MIN_FRAMES]
    return f"media.v3:{hashlib.sha256(canonical_json([limits, audio, versions])).hexdigest()[:16]}"


def stt_spec() -> str:
    """Identifies what a transcript depends on, apart from `extractor_spec`: another model makes only transcripts obsolete."""
    return _moonshine.stt_spec(STT_WINDOW_S, STT_SEEK_S, STT_LEAST_S, SCANNED, N_FFT, HOP, EPS, FLATNESS_MAX, NCC_MIN, FLUX_MIN, MIN_FRAMES)


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _observation(modality: str, locator: str, *, metadata: dict[str, Any] | None = None, **fields: Any) -> dict[str, Any]:
    return {"modality": modality, "locator": locator, "extractor_spec": extractor_spec(), "text_excerpt": "",
            "semantic_objects": [], "acoustic_occurrences": [], "render_png_sha256": None,
            "metadata": {"trust_tier": TRUST_TIER, **(metadata or {})}, **fields}


def _visible(text: str) -> str:
    """Control and invisible characters as escapes, so untrusted text cannot act on whatever displays it."""
    return "".join(c if c.isprintable() or c in "\n\t" else c.encode("unicode_escape").decode() for c in text)


def redact_together(texts: list[str]) -> list[tuple[str, int]]:
    """`(safe text, secrets blanked)` for each text. All are scanned as one document, so a secret that runs from one
    into the next is still found."""
    parts = [text.encode("utf-8", "replace") for text in texts]
    whole = b"\n".join(parts)
    spans = secret_spans(whole)
    safe = redact_visual_text(whole.decode("utf-8"))[0].encode("utf-8") if spans else whole  # same length
    out, start = [], 0
    for part in parts:
        end = start + len(part)
        hits = sum(a < end and start < b for a, b in spans) or int(safe[start:end] != part)
        out.append((_visible(safe[start:end].decode("utf-8")), hits))
        start = end + 1
    return out


# --- Text recognition --------------------------------------------------------------------------------------------------
def ocr_records(output: Any) -> list[tuple[list[list[float]], str, float]]:
    """`(box, text, score)` for each line, from what either package returns: `(lines or None, times)` or an object with
    `boxes`, `txts` and `scores`. Any other shape raises, because an answer not understood is not an empty page."""
    if isinstance(output, tuple):
        lines, _ = output
        rows = [] if lines is None else lines
    elif output.boxes is None and output.txts is None:
        rows = []
    else:
        rows = zip(output.boxes, output.txts, output.scores, strict=True)
    return [([[float(x), float(y)] for x, y in box], str(text), float(score)) for box, text, score in rows]


class Recognizer:
    """Collects rasters while the cheap work runs, then reads them until the deadline. Identical rasters, such as a
    logo repeated on every page, are read once."""

    def __init__(self, deadline: float):
        self.deadline, self.engine, self.missing = deadline, None, None
        self.waiting: list[tuple[dict[str, Any], bytes]] = []
        self.held, self.slowest, self.texts = 0, RASTER_S, {}

    def ready(self) -> bool:
        if self.engine is None and self.missing is None:
            try:
                self.engine = self._load()
            except ImportError:
                self.missing = "unavailable"
            except Exception:  # noqa: BLE001 - e.g. a damaged model file
                self.missing = "failed"
        return self.engine is not None

    @staticmethod
    def _load() -> Any:
        """The installed package's engine, set to return also the lines it is unsure of, which it would drop silently."""
        if (backend := ocr_backend()) is None:
            raise ImportError("no text recognition is installed")
        import onnxruntime as ort
        plain = ort.SessionOptions

        def lean() -> Any:  # RapidOCR builds its own sessions, and not every version lets a caller set threads
            options = plain()
            options.enable_cpu_mem_arena = options.enable_mem_pattern = False
            options.intra_op_num_threads = options.inter_op_num_threads = 1
            options.add_session_config_entry("session.intra_op.allow_spinning", "0")
            return options

        ort.SessionOptions = lean
        package = import_module(backend[0].replace("-", "_"))
        import cv2
        cv2.setNumThreads(THREADS)
        if backend[0] == "rapidocr":
            return package.RapidOCR(params={"Global.text_score": 0.0})
        engine = package.RapidOCR()
        engine.text_score = 0.0
        return engine

    def add(self, observation: dict[str, Any], image: Any) -> None:
        """Queue the bounded RGB image of a whole page, picture or frame. `render_png_sha256` identifies exactly
        the pixels that were inspected."""
        png = io.BytesIO()
        image.save(png, "PNG", optimize=False, compress_level=6)
        data = png.getvalue()
        observation["render_png_sha256"] = _sha(data)
        observation["metadata"]["ocr_status"] = "deferred"
        if self.held + len(data) <= MAX_HELD_PNG_BYTES:
            self.held += len(data)
            self.waiting.append((observation, data))

    def run(self) -> None:
        from PIL import Image
        for observation, data in self.waiting:
            key = observation["render_png_sha256"]
            if key not in self.texts:
                start = time.monotonic()
                if start + self.slowest >= self.deadline:
                    continue
                try:
                    pixels = np.asarray(Image.open(io.BytesIO(data), formats=["PNG"]).convert("RGB"))
                    lines = ocr_records(self.engine(pixels[:, :, ::-1].copy()))  # the models expect BGR
                    read = [text for _, text, score in lines if text.strip() and score >= MIN_LINE_SCORE]
                    # Full-width punctuation is a common misreading, and would hide `password:` from the redactor.
                    self.texts[key] = ("ok" if len(read) == len(lines) else "partial",
                                       unicodedata.normalize("NFKC", "\n".join(read)))
                except Exception:  # noqa: BLE001 - one unreadable raster must not cost the others
                    self.texts[key] = "failed", ""
                self.slowest = max(self.slowest, time.monotonic() - start)
            observation["metadata"]["ocr_status"], observation["text_excerpt"] = self.texts[key]
        self.waiting.clear()


def _finish_text(observations: list[dict[str, Any]]) -> None:
    """Blank secrets across everything recognized in one source, then cut each text to its excerpt. Only here is a picture
    called inspected, and only if all of it was read."""
    for about in (o["metadata"] for o in observations if "ocr_status" in o["metadata"]):
        about["pixels_inspected"] = about["full_page_inspected"] = about["ocr_status"] == "ok"
    read = [o for o in observations if o["metadata"].get("ocr_status") in ("ok", "partial")]
    for observation, (text, hits) in zip(read, redact_together([o["text_excerpt"] for o in read])):
        limit = KEYFRAME_EXCERPT if observation["modality"] == "video_keyframe" else MAX_EXCERPT_CHARS
        observation["text_excerpt"] = text[:limit]
        observation["metadata"].update(secret_hits=hits, excerpt_truncated=len(text) > limit)


# --- PDF pages --------------------------------------------------------------------------------------------------------
def _plain(value: Any) -> Any:
    """`value` as canonical JSON data. Three decimals keep a 0.02 pt move visible and drop float noise."""
    if isinstance(value, float):
        return round(value, 3) + 0.0 if math.isfinite(value) else None
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in value.items()}
    if value is None or isinstance(value, (str, int)):
        return value
    if isinstance(value, (bytes, bytearray)):
        return bytes(value).hex()
    try:
        return [_plain(v) for v in value]
    except TypeError:
        return str(value)


def page_objects(page: Any) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """`(objects, metadata)`: the page's annotations and links, safe to show. Each keeps the `value_digest` that
    `verify_pdf_semantic_objects` looks for, which also covers text too long to show here."""
    objects = pdf_semantic_objects(page)
    raw = [annot.info.get(name) or "" for annot in page.annots() for name in ("title", "subject", "content")]
    raw += [v for link in page.get_links() for v in canonicalize_pdf_link(link).values() if isinstance(v, str)]
    shown, size, cut = [], 0, False
    for item in objects[:MAX_ITEMS]:
        entry = {k: _visible(v)[:MAX_FIELD] if isinstance(v, str) else v for k, v in item.items()}
        cut = cut or bool(item.get("truncated")) or any(isinstance(v, str) and len(v) > MAX_FIELD for v in item.values())
        size += len(canonical_json(entry)) + 1
        if size > MAX_OBJECT_BYTES:
            break
        shown.append(entry)
    return shown, {"objects": len(objects), "secret_hits": sum(redact_visual_text(text)[1] for text in raw),
                   "truncated": cut or len(shown) < len(objects)}


def _shown_images(page: Any) -> list[dict[str, Any]]:
    """The images on the page, refused before any is decoded if one is too large."""
    images = page.get_image_info()
    if any(i["width"] * i["height"] > MAX_INPUT_PIXELS for i in images):
        raise Refused("visual_input_too_large")
    return images


def _listed_forms(resources: Any, depth: int, visit: Any) -> tuple[list[list[str]], int]:
    """`([[name, digest], ...], levels)` of the Form XObjects in a resource dictionary."""
    mupdf = extract._load_fitz().mupdf
    if not resources.m_internal:  # no such entry
        return [], 0
    listed = mupdf.pdf_dict_gets(resources, "XObject")
    if not mupdf.pdf_is_dict(resources) or listed.m_internal and not mupdf.pdf_is_dict(listed):
        raise Refused("malformed_xobject")
    if (count := mupdf.pdf_dict_len(listed) if listed.m_internal else 0) > MAX_XOBJ_COUNT:
        raise Refused("too_many_xobjects")
    found, levels = [], 0
    for i in range(count):
        digest, height = visit(mupdf.pdf_dict_get_val(listed, i), depth)
        if digest:
            found.append([mupdf.pdf_to_name(mupdf.pdf_dict_get_key(listed, i)), digest])
            levels = max(levels, height)
    return sorted(found), levels


def page_forms(page: Any, deadline: float = math.inf) -> list[list[str]] | None:
    """`[[name, digest], ...]` of the Form XObjects in the page's resources, or None if they cannot all be followed: one
    contains itself, is malformed, or goes past a limit or the deadline. A digest covers the form's dictionary, its
    undecoded stream and the forms inside it, so an edit at any level changes it. Object numbers, which a rewrite of the
    file changes, are left out."""
    mupdf, doc = extract._load_fitz().mupdf, page.parent
    count, room = 0, MAX_XOBJ_STREAM_BYTES
    known: dict[tuple[int, int], tuple[str | None, int]] = {}  # a form used in two places is not a cycle
    above: set[tuple[int, int]] = set()

    def take(size: int) -> None:
        nonlocal room
        room -= size
        if room < 0:
            raise Refused("xobjects_too_large")

    def written(number: int) -> str:
        text = doc.xref_object(number, compressed=True)
        take(len(text))
        return re.sub(r"\b\d+ \d+ R\b", "R", text)

    def visit(obj: Any, depth: int) -> tuple[str | None, int]:
        """`(digest, levels)`, or `(None, 0)` for an image."""
        nonlocal count
        if time.monotonic() >= deadline:
            raise Refused("deferred")
        if not (mupdf.pdf_is_indirect(obj) and mupdf.pdf_is_stream(obj)):
            raise Refused("malformed_xobject")
        identity = mupdf.pdf_to_num(obj), mupdf.pdf_to_gen(obj)
        if identity in above:
            raise Refused("xobject_cycle")
        if identity not in known:
            if (count := count + 1) > MAX_XOBJ_COUNT:
                raise Refused("too_many_xobjects")
            kind = mupdf.pdf_to_name(mupdf.pdf_dict_gets(obj, "Subtype"))
            if not kind:
                raise Refused("malformed_xobject")
            known[identity] = form(obj, identity, depth) if kind == "Form" else (None, 0)
        digest, levels = known[identity]
        if depth + levels - 1 > MAX_XOBJ_DEPTH:
            raise Refused("xobjects_too_deep")
        return digest, levels

    def form(obj: Any, identity: tuple[int, int], depth: int) -> tuple[str, int]:
        if depth > MAX_XOBJ_DEPTH:
            raise Refused("xobjects_too_deep")
        if (entries := mupdf.pdf_dict_len(obj)) > MAX_XOBJ_COUNT:
            raise Refused("malformed_xobject")
        about = [["", written(identity[0])]]
        for i in range(entries):  # entries kept in an object of their own, except streams
            value = mupdf.pdf_dict_get_val(obj, i)
            if mupdf.pdf_is_indirect(value) and not mupdf.pdf_is_stream(value):
                about.append([mupdf.pdf_to_name(mupdf.pdf_dict_get_key(obj, i)), written(mupdf.pdf_to_num(value))])
        if (declared := mupdf.pdf_dict_get_int(obj, mupdf.PDF_ENUM_NAME_Length)) > room:
            take(declared)
        raw = mupdf.pdf_load_raw_stream(obj).fz_buffer_extract()
        take(len(raw))
        above.add(identity)
        inside, levels = _listed_forms(mupdf.pdf_dict_gets(obj, "Resources"), depth + 1, visit)
        above.discard(identity)
        return _sha(canonical_json([about, _sha(raw), inside])), levels + 1

    try:
        resources = mupdf.pdf_dict_get_inheritable(mupdf.pdf_page_from_fz_page(page.this).obj(),
                                                   mupdf.PDF_ENUM_NAME_Resources)
        return _listed_forms(resources, 1, visit)[0]
    except Exception:  # noqa: BLE001 - the page is then looked at instead
        return None


def v2_page_dep_sig(page: Any, number: int, forms: list[list[str]] | None) -> str:
    """A digest of what the page shows and links to, or `unknown`, also if its `forms` are (see `page_forms`). It only
    orders re-reading and never proves that an old observation still holds."""
    if forms is None:
        return "unknown"
    try:
        _shown_images(page)
        images = [[i["bbox"], i["transform"], i["width"], i["height"], i["digest"]]
                  for i in page.get_image_info(hashes=True)]
        annots = [[a.type[1], canonical_rect(a.rect), *(a.info.get(k) or "" for k in ("title", "subject", "content")),
                   a.flags, a.opacity, a.colors, a.border, a.vertices] for a in page.annots()]
        return _sha(canonical_json({
            "text_sha": _sha(extract._pdf_page_bytes(page, number, extract._pdf_flags(extract._load_fitz()))),
            "image_info_hashes": _plain(images),
            "read_contents_sha": _sha(page.read_contents() or b""),
            "form_xobjects_sha": _sha(canonical_json(forms)),
            "annot_sha": _sha(canonical_json(_plain(annots))),
            "canonical_links_sha": _sha(canonical_json([canonicalize_pdf_link(link) for link in page.get_links()]))}))
    except Exception:  # noqa: BLE001 - a page without a signature is simply read in its normal turn
        return "unknown"


def render(page: Any) -> Any:
    """The whole page as an RGB image, like the one that is served. The scale is lowered until the exact integer pixel
    box fits."""
    from PIL import Image
    fitz = extract._load_fitz()
    scale, width, height = fit_page_scale(page.rect, MAX_DPI)
    pix = page.get_pixmap(matrix=fitz.Matrix(scale, scale), colorspace=fitz.csRGB, alpha=False)
    if (pix.width, pix.height) != (width, height):
        raise Refused("visual_input_malformed", "unexpected render size")
    return Image.frombytes("RGB", (pix.width, pix.height), pix.samples_mv, "raw", "RGB", pix.stride)


def _tables(page: Any, number: int) -> tuple[str, dict[str, Any] | None]:
    """`(status, observation)`. Cells are joined by tabs, so a label and its value stay next to each other."""
    if len(page.read_contents() or b"") > MAX_TABLE_CONTENT_BYTES:
        return "too_complex", None
    tables = ["\n".join("\t".join(" ".join((cell or "").split()) for cell in row) for row in table.extract())
              for table in page.find_tables().tables]
    if not any(text.strip() for text in tables):
        return "none", None
    [(text, hits)] = redact_together(["\n\n".join(tables)])
    meta = {"tables": len(tables), "secret_hits": hits, "excerpt_truncated": len(text) > MAX_EXCERPT_CHARS}
    return "ok", _observation("pdf_table", f"pdf:page={number}", text_excerpt=text[:MAX_EXCERPT_CHARS], metadata=meta)


def _inspect_pixels(page: Any, number: int, text: bytes, look: bool, ocr: Recognizer) -> dict[str, Any] | None:
    """Queue the whole page if `look`, or if it has an image, drawing, no text, or text that may not describe its marks."""
    observation = _observation("pdf_page_ocr", f"pdf:page={number}")
    try:
        images = _shown_images(page) or page.get_images()  # the renderer asks for an inspection for either
        try:
            drawings = bool(page.get_drawings())
        except Exception:  # an unreadable drawing list cannot make the text layer sufficient
            drawings = True
        if not (look or images or drawings or not text.strip() or extract._is_ocr_candidate(page, number, text)):
            return None
        if ocr.ready():
            ocr.add(observation, render(page))
        else:
            observation["metadata"]["ocr_status"] = ocr.missing
    except (Refused, VisualOpenError) as exc:
        observation["metadata"]["ocr_status"] = exc.reason
    return observation


def read_pdf(raw: bytes, task: dict[str, Any], result: dict[str, Any], ocr: Recognizer) -> None:
    """`result["pages"]` gets the status and signature of each requested page. With `signatures`, `result["page_sigs"]`
    gets the short signature of every page of the file, so a caller can choose what to read next."""
    fitz = extract._load_fitz()
    doc = extract._open_pdf(fitz, raw)
    late = lambda: time.monotonic() >= ocr.deadline
    try:
        result.update(page_count=doc.page_count, pages=[])
        for number in task["pages"]:
            entry, found = {"page": number, "status": "ok"}, []
            result["pages"].append(entry)
            if number >= doc.page_count or late():
                entry["status"] = "deferred" if number < doc.page_count else "no_such_page"
                continue
            try:
                page = extract._load_pdf_page(doc, number)
                forms = page_forms(page, ocr.deadline)
                entry["v2_page_dep_sig"] = sig = v2_page_dep_sig(page, number, forms)
                objects, about = page_objects(page)
                if objects:
                    found.append(_observation("pdf_annot_link", f"pdf:page={number}", semantic_objects=objects,
                                              metadata=about))
                text = extract._pdf_page_bytes(page, number, extract._pdf_flags(fitz))
                if (pixels := _inspect_pixels(page, number, text, bool(forms) or sig == "unknown", ocr)) is not None:
                    found.append(pixels)
                entry["table_status"], table = _tables(page, number)
                if table:
                    found.append(table)
            except Exception as exc:  # noqa: BLE001 - one bad page must not cost the others
                entry.update(status=getattr(exc, "reason", "failed"), error=type(exc).__name__)
            result["observations"] += found
            fitz.TOOLS.store_shrink(100)  # decoded images of the last page
        if task.get("signatures"):
            result["page_sigs"] = []
            for number in range(doc.page_count):
                page = None if late() else extract._load_pdf_page(doc, number)
                sig = "unknown" if page is None else v2_page_dep_sig(page, number, page_forms(page, ocr.deadline))
                result["page_sigs"].append(sig[:16])
        if doc.is_repaired:  # MuPDF can repair a damaged file while it loads pages
            raise Refused("corrupt_pdf")
    finally:
        doc.close()


# --- Images and video --------------------------------------------------------------------------------------------------
def read_image(raw: bytes, task: dict[str, Any], result: dict[str, Any], ocr: Recognizer) -> None:
    kind, width, height = image_header_size(io.BytesIO(raw), len(raw))
    observation = _observation("image_ocr", "image", metadata={"format": kind, "width": width, "height": height})
    if ocr.ready():
        ocr.add(observation, load_bounded_image(io.BytesIO(raw), len(raw), task["raw_sha256"]))
    else:
        observation["metadata"]["ocr_status"] = ocr.missing
    result["observations"].append(observation)


def read_video(raw: bytes, task: dict[str, Any], result: dict[str, Any], ocr: Recognizer) -> None:
    """Up to `MAX_KEYFRAMES` keyframes spread over the video."""
    # Naming the container keeps the library from guessing one, such as a playlist, that opens other files.
    container = {".mp4": "mp4", ".mkv": "matroska", ".webm": "matroska"}.get(Path(task["source_id"]).suffix.lower())
    if container is None:
        raise Refused("unsupported_video")
    import av
    with av.open(io.BytesIO(raw), format=container) as video:
        if not video.streams.video:
            raise Refused("no_video_stream")
        stream = video.streams.video[0]
        codec = stream.codec_context
        if not 0 < codec.width * codec.height <= MAX_INPUT_PIXELS:
            raise Refused("visual_input_too_large", f"{codec.width}x{codec.height} pixels")
        codec.options = {"max_pixels": str(MAX_INPUT_PIXELS)}  # also holds if the size changes mid-stream
        codec.thread_count, codec.skip_frame = THREADS, "NONKEY"
        marks = sorted({p.pts for p in video.demux(stream) if p.is_keyframe and p.pts is not None})
        spread = {round(i * (len(marks) - 1) / (MAX_KEYFRAMES - 1)) for i in range(MAX_KEYFRAMES)} if marks else ()
        seen = set()
        for mark in (marks[i] for i in sorted(spread)):
            if time.monotonic() >= ocr.deadline:
                break
            video.seek(mark, stream=stream)
            frame = next(video.decode(stream), None)
            if frame is None or frame.pts is None or frame.pts in seen:
                continue
            seen.add(frame.pts)
            at = float(frame.pts * stream.time_base)
            observation = _observation("video_keyframe", f"video:t={at:.3f}", metadata={
                "time_s": round(at, 6), "width": frame.width, "height": frame.height, "keyframes": len(marks)})
            result["observations"].append(observation)
            if ocr.ready():
                image = frame.to_image().convert("RGB")
                image.thumbnail((KEYFRAME_EDGE, KEYFRAME_EDGE))
                ocr.add(observation, image)
            else:
                observation["metadata"]["ocr_status"] = ocr.missing


# --- Audio ------------------------------------------------------------------------------------------------------------
class Wav(NamedTuple):
    pcm: memoryview
    channels: int
    rate: int
    width: int  # bytes per sample

    @property
    def samples(self) -> int:
        return len(self.pcm) // (self.channels * self.width)

    @property
    def frames(self) -> int:
        return 1 + (self.samples - N_FFT) // HOP if self.samples >= N_FFT else 0

    def mono_slice(self, start: int, stop: int) -> np.ndarray:
        """The samples from `start` to `stop` as one channel. Of all the channels no more than `BLOCK_FRAMES` samples are held
        at a time: many channels at a high rate would take hundreds of MiB."""
        step, out = self.channels * self.width, np.empty(max(0, min(stop, self.samples) - start), np.float32)
        for at in range(0, out.size, BLOCK_FRAMES):
            some = out[at:at + BLOCK_FRAMES]
            raw = np.frombuffer(self.pcm[(start + at) * step:(start + at + some.size) * step], np.uint8)
            if self.width == 1:
                x = (raw.astype(np.float32) - 128.0) / 128.0
            elif self.width == 3:  # the three bytes become the top of a 32-bit integer
                wide = np.zeros((raw.size // 3, 4), np.uint8)
                wide[:, 1:] = raw.reshape(-1, 3)
                x = wide.view("<i4").ravel().astype(np.float32) / 2.0**31
            else:
                x = raw.view(f"<i{self.width}").astype(np.float32) / 2.0 ** (8 * self.width - 1)
            some[:] = x.reshape(-1, self.channels).mean(axis=1)
        return out


def parse_wav(raw: bytes) -> Wav:
    """The PCM of a WAV file, checked against its header without copying or decoding any of it."""
    if len(raw) > MAX_INPUT_BYTES:
        raise Refused("input_too_large")
    if raw[:4] != b"RIFF" or raw[8:12] != b"WAVE":
        raise Refused("malformed_wav", "not a RIFF/WAVE file")
    view, fmt, pos = memoryview(raw), None, 12
    if struct.unpack_from("<I", raw, 4)[0] > len(raw) - 8:
        raise Refused("malformed_wav", "shorter than its header declares")
    while pos + 8 <= len(raw):
        name, size = struct.unpack_from("<4sI", raw, pos)
        body = view[pos + 8:pos + 8 + size]
        if len(body) != size:
            raise Refused("malformed_wav", "a chunk is shorter than it declares")
        if name == b"fmt ":
            if size < 16:
                raise Refused("malformed_wav", "incomplete format")
            tag, channels, rate, _, align, bits = struct.unpack_from("<HHIIHH", body)
            if tag == 0xFFFE and size >= 40:  # extensible: the real format leads the sub-format field
                tag = struct.unpack_from("<H", body, 24)[0]
            fmt = channels, rate, bits // 8
            if tag != 1 or bits % 8 or not (1 <= channels <= 8 and 8_000 <= rate <= 192_000 and 1 <= bits // 8 <= 4):
                raise Refused("unsupported_wav", f"format {tag}, {channels} channels, {rate} Hz, {bits} bits")
            if align != channels * bits // 8:
                raise Refused("malformed_wav", "inconsistent format")
        elif name == b"data":
            if fmt is None or size % (fmt[0] * fmt[2]):
                raise Refused("malformed_wav", "the data does not match a format")
            wav = Wav(body, *fmt)
            if wav.samples > 3_600.0 * wav.rate:
                raise Refused("input_too_large", "longer than one hour")
            return wav
        pos += 8 + size + size % 2
    raise Refused("malformed_wav", "no audio data")


def _spectra(wav: Wav) -> Iterator[tuple[int, np.ndarray, np.ndarray, np.ndarray]]:
    """`(first frame, shape, flatness, valid)` in blocks of at most `BLOCK_FRAMES` samples. A row of `shape` is a power
    spectrum minus its mean, scaled to length 1, so loudness cancels; a frame without any shape is not `valid`."""
    window, step = np.hanning(N_FFT), (BLOCK_FRAMES - N_FFT) // HOP + 1
    for first in range(0, wav.frames, step):
        last = min(first + step, wav.frames) - 1
        x = wav.mono_slice(first * HOP, last * HOP + N_FFT)
        power = np.abs(np.fft.rfft(np.lib.stride_tricks.sliding_window_view(x, N_FFT)[::HOP] * window, axis=1)) ** 2 + EPS
        mean = power.mean(axis=1)
        flatness = np.exp(np.log(power).mean(axis=1)) / mean
        power -= mean[:, None]
        norm = np.linalg.norm(power, axis=1)
        valid = norm > 1e-9 * mean  # below that the difference from flat is rounding error
        power[~valid] = 0.0
        yield first, (power / np.where(valid, norm, 1.0)[:, None]).astype(np.float32), flatness, valid


def _frame_track(wav: Wav) -> tuple[np.ndarray, np.ndarray]:
    """Per frame: whether it is a candidate (valid and not flat), and its coherence with the frame before."""
    candidate, coherence = np.zeros(wav.frames, bool), np.zeros(wav.frames, np.float32)
    before = np.zeros((1, N_FFT // 2 + 1), np.float32)  # an invalid row is all zeros, so its coherence is 0
    for first, shape, flatness, valid in _spectra(wav):
        block = slice(first, first + len(shape))
        candidate[block] = valid & (flatness <= FLATNESS_MAX)
        coherence[block] = np.einsum("ij,ij->i", shape, np.concatenate([before, shape[:-1]]))
        before = shape[-1:]
    return candidate, coherence


def _active(candidate: np.ndarray, coherence: np.ndarray) -> tuple[list[tuple[int, int]], float]:
    """`(spans, median flux)`: runs `[a, b)` of at least `MIN_FRAMES` structured, coherent frames."""
    on = candidate & (coherence >= NCC_MIN)
    edges = np.flatnonzero(np.diff(np.concatenate([[0], on.view(np.int8), [0]])))
    spans = [(int(a), int(b)) for a, b in zip(edges[::2], edges[1::2]) if b - a >= MIN_FRAMES]
    if not spans:
        return [], 0.0
    together = np.concatenate([coherence[a:b] for a, b in spans])
    # For two vectors of length 1, |p - q| / sqrt(2) equals sqrt(1 - p.q).
    return spans, float(np.median(np.sqrt(np.maximum(0.0, 1.0 - together))))


def _peaks(score: np.ndarray, rate: int) -> list[int]:
    """Local maxima of at least `PEAK_RATIO` of the highest, the first and last index included. A plateau counts once,
    at its middle. Of peaks closer than `PEAK_GAP_S`, the highest stays."""
    if not score.size or (top := float(score.max())) <= 0:
        return []
    starts = np.concatenate([[0], np.flatnonzero(np.diff(score)) + 1])
    ends = np.concatenate([starts[1:], [score.size]])
    level = np.concatenate([[-np.inf], score[starts], [-np.inf]])
    high = (level[1:-1] > level[:-2]) & (level[1:-1] > level[2:]) & (level[1:-1] >= PEAK_RATIO * top)
    at = (starts[high] + ends[high] - 1) // 2
    gap, keep = max(1, int(PEAK_GAP_S * rate / HOP)), np.ones(at.size, bool)
    for i in np.argsort(-score[at], kind="stable"):
        if keep[i]:
            keep[np.searchsorted(at, at[i] - gap, "right"):np.searchsorted(at, at[i] + gap, "left")] = False
            keep[i] = True
    return at[keep].tolist()


def _heard(status: str, found: list[tuple[int, int, float]], rate: int) -> dict[str, Any]:
    """The answer for `(first frame, last frame, score)` matches. More than one means none may be named as the one."""
    return {"activity_status": status,
            "acoustic_occurrences": [{"start_s": round(a * HOP / rate, 6), "end_s": round((b * HOP + N_FFT) / rate, 6),
                                      "score": round(min(1.0, s), 4)} for a, b, s in found[:MAX_ITEMS]],
            "occurrence_count": len(found), "ambiguous_occurrences": len(found) > 1,
            "transcript_text": None, "abstention": "acoustic_activity_only"}


def audio_activity(wav: Wav) -> dict[str, Any]:
    """Where the recording holds structured, changing sound. An occurrence is an active span that contains a peak of
    the frame-to-frame coherence; silence, white noise and steady tones give none. It says nothing about words."""
    candidate, coherence = _frame_track(wav)
    spans, flux = _active(candidate, coherence)
    if not spans or flux < FLUX_MIN:
        return _heard("stationary" if spans else "no_structured_activity", [], wav.rate)
    score = np.zeros_like(coherence)
    for a, b in spans:
        score[a:b] = coherence[a:b]
    starts, best = np.array([a for a, _ in spans]), {}
    for peak in _peaks(score, wav.rate):
        span = int(np.searchsorted(starts, peak, "right")) - 1
        best[span] = max(best.get(span, 0.0), float(score[peak]))
    return _heard("active", [(spans[i][0], spans[i][1] - 1, s) for i, s in sorted(best.items())], wav.rate)


def match_audio_query_clip(query_wav_bytes: bytes, target_wav_bytes: bytes) -> dict[str, Any]:
    """Where the target sounds like the query clip: the mean product of their frame shapes at every offset, kept at
    peaks of at least `NCC_MIN`. An occurrence runs from the query's first structured frame to its last. A clip that is
    too short, too long, steady, or sampled at another rate gives no occurrence. Raises `Refused` for a bad file."""
    query, target = parse_wav(query_wav_bytes), parse_wav(target_wav_bytes)
    if query.rate != target.rate:
        return _heard("sample_rate_mismatch", [], target.rate)
    if query.frames > MAX_QUERY_FRAMES:
        return _heard("query_too_long", [], target.rate)
    candidate, coherence = _frame_track(query)
    frames = np.flatnonzero(candidate)
    if frames.size < MIN_FRAMES:
        return _heard("query_too_short", [], target.rate)
    spans, flux = _active(candidate, coherence)
    if spans and flux < FLUX_MIN:  # a steady sound matches equally well all along another one: no place to name
        return _heard("stationary", [], target.rate)
    shape = np.concatenate([part for _, part, _, _ in _spectra(query)])[frames]
    offsets = frames - frames[0]
    score = np.zeros(max(0, target.frames - int(offsets[-1])), np.float32)
    for first, block, _, _ in _spectra(target):  # invalid target frames are zero rows: they add nothing
        for t, row in enumerate(block @ shape.T, first):
            start = t - offsets
            inside = (start >= 0) & (start < score.size)
            score[start[inside]] += row[inside]
    score /= frames.size
    found = [(p, p + int(offsets[-1]), float(score[p])) for p in _peaks(score, target.rate) if score[p] >= NCC_MIN]
    return _heard("matched" if found else "no_match", found, target.rate)


def speech_window(wav: Wav, start: int) -> tuple[int, bool]:
    """`(end, whether it holds structured, changing sound)` of the window that begins at sample `start`."""
    def part(stop: int) -> Wav:
        step = wav.channels * wav.width
        return wav._replace(pcm=wav.pcm[start * step:stop * step])

    end = min(start + int(STT_WINDOW_S * wav.rate), wav.samples)
    if end < wav.samples:
        whole = part(end)
        first = max(0, whole.frames - int(STT_SEEK_S * wav.rate / HOP))
        quiet = np.ones(whole.frames, np.int8)
        for a, b in _active(*_frame_track(whole))[0]:
            quiet[a:b] = 0
        edges = np.flatnonzero(np.diff(np.concatenate([[0], quiet[first:], [0]])))
        if edges.size:
            a, b = max(zip(edges[::2], edges[1::2]), key=lambda run: run[1] - run[0])
            end = start + (first + int(a + b) // 2) * HOP + N_FFT // 2
    return end, audio_activity(part(end))["activity_status"] == "active"


def _speech_input(wav: Wav, start: int, end: int) -> np.ndarray:
    sound = wav.mono_slice(start, end)
    if wav.rate != _moonshine.RATE:
        from scipy.signal import resample_poly
        common = math.gcd(wav.rate, _moonshine.RATE)
        sound = resample_poly(sound, _moonshine.RATE // common, wav.rate // common)
    return np.clip(sound, -1.0, 1.0).astype(np.float32, copy=False)


class Heard(NamedTuple):
    start: int
    end: int
    status: str
    text: str = ""


def read_speech(wav: Wav, task: dict[str, Any], result: dict[str, Any], deadline: float) -> None:
    """Transcribe from `start_sample` on. A window is released only once both of its neighbours were read too, because half
    of a secret may be in either; next to one that could not be read it is withheld. Silence keeps nothing apart: what was said
    before it still counts as the neighbour. So `context_sample` is where the last window with words before `start_sample`
    begins, or the last one if there were none yet, and None if what was last said there was not read. `gaps` lists the windows without a transcript that may
    hold speech. If `next_sample` is `start_sample`, nothing was achieved."""
    start, before, most = task["start_sample"], task.get("context_sample"), task.get("windows", STT_WINDOWS)
    status, folder = _moonshine.find_model()
    result.update(stt_status=status, stt_spec=stt_spec(), next_sample=start, context_sample=before,
                  complete=start >= wav.samples, gaps=[])
    if folder is None:
        return

    def hear(at: int) -> Heard:
        end, lively = speech_window(wav, at)
        if not lively or end - at < STT_LEAST_S * wav.rate:
            return Heard(at, end, "no_speech")
        try:
            text = _moonshine.load(folder).transcribe(_speech_input(wav, at, end), deadline)
            return Heard(at, end, "ok", unicodedata.normalize("NFKC", text))
        except _moonshine.Abstained as exc:
            return Heard(at, end, exc.reason)
        except (OSError, _moonshine.NotPinned):  # its files changed since they were looked for
            result["stt_status"] = "model_invalid"
            return Heard(at, end, "inference_error")
        except Exception:  # noqa: BLE001 - e.g. no memory for the model
            return Heard(at, end, "inference_error")

    windows = []
    if before is not None and before < start:  # only the last words, not every silent window since
        windows.append(hear(before))
        if windows[-1].status in UNFINISHED:
            return
    first = len(windows)
    spoken = any(w.status == "ok" for w in windows)
    clear = (first > 0 or start == 0) and all(w.status in SCANNED for w in windows)
    at = start
    while at < wav.samples and len(windows) - first <= most:  # one more than are released
        if time.monotonic() >= deadline:
            break
        windows.append(hear(at))
        if windows[-1].status in UNFINISHED:
            break
        at = windows[-1].end
    said = [i for i, w in enumerate(windows) if w.text]
    # All of them, before any is cut or leaves this process.
    texts = dict(zip(said, redact_together([windows[i].text for i in said])))
    ms = lambda sample: sample * 1000 // wav.rate
    for i, w in list(enumerate(windows))[first:first + most]:
        last = w.end >= wav.samples
        if w.status in UNFINISHED or not last and (i + 1 == len(windows) or windows[i + 1].status in UNFINISHED):
            break
        if w.status == "ok" and clear and (last or windows[i + 1].status in SCANNED):
            text, hits = texts[i]
            result["observations"].append(_observation(
                "audio_transcript", f"audio:t={ms(w.start)}-{ms(w.end)}", extractor_spec=result["stt_spec"],
                text_excerpt=text[:MAX_EXCERPT_CHARS],
                metadata={"start_ms": ms(w.start), "end_ms": ms(w.end), "stt_status": "ok", "secret_hits": hits,
                          "excerpt_truncated": len(text) > MAX_EXCERPT_CHARS}))
        elif w.status != "no_speech":
            result["gaps"].append([ms(w.start), ms(w.end), "context_unscanned" if w.status == "ok" else w.status])
        if w.status == "ok":
            clear, spoken, before = True, True, w.start
        elif w.status != "no_speech":
            clear, spoken, before = False, False, None
        elif clear and not spoken:
            before = w.start
        result.update(next_sample=w.end, context_sample=before, complete=last)


def read_audio(raw: bytes, task: dict[str, Any], result: dict[str, Any], ocr: Recognizer) -> None:
    wav = parse_wav(raw)
    if task.get("start_sample") is not None:
        read_speech(wav, task, result, ocr.deadline)
        return
    heard = audio_activity(wav)
    result.update(sample_rate=wav.rate, samples=wav.samples)
    result["observations"].append(_observation(
        "audio_activity", "audio", acoustic_occurrences=heard.pop("acoustic_occurrences"),
        metadata={"source_occurrence_id": task["occurrence_id"], "sample_rate": wav.rate, "channels": wav.channels,
                  "duration_s": round(wav.samples / wav.rate, 6), **heard}))


# --- One request ------------------------------------------------------------------------------------------------------
READERS = dict(zip(TASKS, (read_pdf, read_image, read_audio, read_video)))


def parse_request(raw: bytes) -> tuple[dict[str, Any], list[tuple[str, dict[str, Any]]]]:
    """`(custody, [(task kind, task), ...])`, or ValueError. Too much work is an error: nothing is dropped silently."""
    if len(raw) > MAX_BYTES:
        raise ValueError(f"the request is over {MAX_BYTES} bytes")
    request = json.loads(raw)
    custody = request.get("custody") if isinstance(request, dict) else None
    if not isinstance(custody, dict) or any(custody.get(k) is None for k in CUSTODY):
        raise ValueError(f"the request must be an object whose `custody` has {', '.join(CUSTODY)}")
    if len(json.dumps(custody)) > MAX_CUSTODY_BYTES:
        raise ValueError(f"custody is over {MAX_CUSTODY_BYTES} bytes")
    if unknown := set(request) - {"custody", *TASKS}:
        raise ValueError(f"unknown fields: {sorted(unknown)[:5]}")
    tasks, units = [], 0
    for kind in TASKS:
        listed = request.get(kind, [])
        if not isinstance(listed, list):
            raise ValueError(f"{kind} must be a list")
        for task in listed:
            if not (isinstance(task, dict) and all(isinstance(task.get(k), str) for k in ("source_id", "raw_sha256", "path"))
                    and len(task["source_id"]) <= 4096 and re.fullmatch(r"[0-9a-f]{64}", task["raw_sha256"])
                    and type(task.get("occurrence_id")) in (str, int) and len(str(task["occurrence_id"])) <= 256
                    and Path(task["path"]).is_absolute()):
                raise ValueError(f"each entry of {kind} needs source_id, occurrence_id, raw_sha256 and an absolute path")
            if kind == "pdf_pages":
                pages = task.get("pages")
                if not (isinstance(pages, list) and all(type(p) is int and p >= 0 for p in pages)
                        and len(set(pages)) == len(pages) and (pages or task.get("signatures"))):
                    raise ValueError("pages must be a list of distinct page numbers from 0, empty only with signatures")
            if kind == "audio_wavs":
                start, before = task.get("start_sample"), task.get("context_sample")
                if any(at is not None and not (type(at) is int and at >= 0) for at in (start, before)) or (
                        before is not None and (start is None or before >= start)):
                    raise ValueError("start_sample must be a sample number from 0, and context_sample one before it")
                if task.get("windows", 1) not in range(1, STT_WINDOWS + 1):
                    raise ValueError(f"windows must be from 1 to {STT_WINDOWS}")
            units += max(1, len(task["pages"])) if kind == "pdf_pages" else 1
            tasks.append((kind, task))
    if units > MAX_UNITS:
        raise ValueError(f"{units} pages and files requested; the limit is {MAX_UNITS}")
    return custody, tasks


def read_source(task: dict[str, Any]) -> bytes:
    """The file's bytes: its size is checked before any is read, and they must hash to what the caller asked for."""
    try:
        with open(task["path"], "rb") as f:
            if os.fstat(f.fileno()).st_size > MAX_INPUT_BYTES:
                raise Refused("input_too_large")
            raw = f.read(MAX_INPUT_BYTES + 1)
    except OSError as exc:
        raise Refused("unreadable", type(exc).__name__) from exc
    if len(raw) > MAX_INPUT_BYTES:
        raise Refused("input_too_large")
    if _sha(raw) != task["raw_sha256"]:
        raise Refused("stale_source")
    return raw


def answer(raw: bytes) -> dict[str, Any]:
    custody, status = None, "invalid_request"
    try:
        custody, tasks = parse_request(raw)
        status, results, ocr = "failed", [], Recognizer(time.monotonic() + WORK_S)
        for kind, task in tasks:
            result = {**{k: task[k] for k in ("source_id", "occurrence_id", "raw_sha256")}, "task": kind,
                      "status": "ok", "observations": []}
            results.append(result)
            try:
                if time.monotonic() >= ocr.deadline:
                    raise Refused("deferred")
                READERS[kind](read_source(task), task, result, ocr)
            except Exception as exc:  # noqa: BLE001 - one bad file must not cost the others
                missing = isinstance(exc, (ImportError, extract.ExtractorUnavailableError))
                reason = getattr(exc, "reason", "failed")
                # Only the type: a library's message may quote the file.
                result.update(status="unavailable" if missing else reason, error=type(exc).__name__, observations=[])
        ocr.run()
        for result in results:
            _finish_text(result["observations"])
        return {"ok": True, "status": "ok", "extractor_spec": extractor_spec(), "custody": custody, "results": results}
    except Exception as exc:  # noqa: BLE001 - the caller gets a reason, not a traceback
        return {"ok": False, "status": status, "extractor_spec": None, "custody": custody, "results": [],
                "error": f"{type(exc).__name__}: {exc}"[:500]}


def main() -> int:
    wire = os.dup(1)  # the answer owns the real stdout; anything a library prints goes to stderr
    os.dup2(2, 1)
    with os.fdopen(wire, "wb") as out:
        reply = answer(sys.stdin.buffer.read(MAX_BYTES + 1))
        out.write(json.dumps(reply, separators=(",", ":")).encode("ascii") + b"\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
