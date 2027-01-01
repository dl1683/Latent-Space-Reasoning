"""Reads PDF pages, images, WAV audio and parts of videos once, in a process that then exits.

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
A video names also the `corpus_root` it is in and the `index_dir` it must not be in, and is read only while the open file is exactly
that one. It is asked for in three ways, one per request, so that what each needs in memory is never held together. As it is: some
of its keyframes, and the text in them. With `task_start_ms`: the numbers of `temporal.py` for the next `slice_ms`, written to
`shard_dir`, or without one sent back as `shard_b64`; `complete_until_ms` says where to go on. With `start_sample`: what is said
in it, as for an audio file. Three more ways are for somebody who waits for them. With `sheet` as `[start_ms, end_ms]`: one PNG of up to nine
pictures of that part, if each may be shown, and in `tiles` what was found in each, also if they may not. With `keyframe` as `[ms, digest]`: the
picture that was read when the video was indexed, if it is made again to the last byte. With `refine` as a list of such
parts, and perhaps a `region` of the picture: how the pictures in them move, looked at much more closely than a slice is, until
`refine_until_ms` by the clock at the latest. All its times count from the first moment of any of its streams, in every answer.
RapidOCR (as `rapidocr` or `rapidocr-onnxruntime`) and PyAV are optional: without them the status is `unavailable`.
"""
from __future__ import annotations

import os

if __name__ == "__main__":
    os.environ["OPENBLAS_NUM_THREADS"] = "1"  # unused here, and each extra thread commits tens of MiB

import base64
import contextlib
import hashlib
import io
import itertools
import json
import math
import re
import struct
import sys
import time
import unicodedata
from collections import deque
from fractions import Fraction
from functools import lru_cache
from importlib import import_module, metadata
from inspect import signature
from pathlib import Path
from typing import Any, BinaryIO, Callable, Iterator, NamedTuple, Protocol

import numpy as np

from . import _moonshine, chunk, extract, ram_guard, temporal
from .extract import canonical_json
from .media_obs import (MAX_EXCERPT_CHARS, MAX_ITEMS, MIN_LINE_SCORE, OCR_PACKAGES, TRUST_TIER, canonical_rect,
                        canonicalize_pdf_link, ocr_backend)
from .traces import _hex, video_at
from .visual_open import (FOOTER_H, MAX_DPI, MAX_EDGE, MAX_INPUT_BYTES, MAX_INPUT_PIXELS, MAX_PIXELS, MAX_PNG_BYTES, MAX_TILES, MAX_VIDEO_BYTES,
                          MAX_VIDEO_RENDER_MS, TILE_SIZES, VIDEO_READ_BYTES, Unread, VisualOpenError, fit_page_scale, image_header_size,
                          load_bounded_image, pdf_semantic_objects, redact_visual_text, render_video_contact_sheet, secret_spans, tile_sizes_for)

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
# One request measures so much of a video, or up to the last whole second it gets to in time. The pictures get `VISUAL_SHARE`
# of the time, for the sound of the same seconds is read after them.
VIDEO_SLICE_MS, MAX_SLICE_MS, MAX_VIDEO_MS, VISUAL_SHARE = 30_000, 120_000, 6 * 3_600_000, 0.8
# This process may not grow by more than `MAX_CLIP_BYTES` while it reads a video, with the models that it loads for it. A decoder
# holds several whole pictures: this many are assumed, and a video whose would not fit is refused before it is begun. What they may
# take leaves room for the rest: 4K at 10 bits, 174 MB by this count, really takes from 183 to 231 MB, and at 8 bits up to 142 MB.
DECODER_PICTURES, MAX_DECODER_BYTES, MAX_CLIP_BYTES = 7, 160_000_000, 200_000_000
# Somebody waits for these. A tile is read only if it is expected to be done by `SHEET_S`; what was read by then is remembered. Up to
# `MAX_REFINED` parts of `MAX_REFINED_MS` together are looked at more closely, until `REFINE_S`.
SHEET_S, TILE_S, REFINE_S, MAX_REFINED, MAX_REFINED_MS, MAX_KNOWN_TILES, MAX_TILE_TEXT = 40.0, 6.0, 8.0, 3, 30_000, 512, 600
# All that one such request may decode, the pictures before the parts it asks for included, and how much time these may be of. Parts within
# `ONE_PASS_MS` are read in one go, for what lies between them would mostly be decoded for each of them anyway.
MAX_DECODED_FRAMES, MAX_PREROLL_MS, ONE_PASS_MS = 9_000, 300_000, 15_000
MAX_SAMPLE = 32  # how many pictures of a part, 64x48 and gray, tell what it usually looks like
HOLD_PREROLL_MS = 8_000  # what is decoded before a slice, to find a picture that is still shown when it begins
MAX_PENDING = 256  # packets whose pictures did not come out of the decoder yet, of which it is remembered how long they are shown
SEEK_BACK_MS = 0, 2_000, 10_000, 60_000  # how much further back to look for a place from which decoding can begin
MAX_SEEK_SHORT_MS = 30_000  # how far before that place a jump by the index of the sound may land before that of the container is tried
# Sound: how much is kept to be read again, how far ahead is decoded rather than jumped to, what is decoded before a place so that
# the codec has settled, and how much the last frame of a codec may reach beyond the end of a part that is the last one.
PCM_KEEP_S, PCM_JUMP_S, PCM_SETTLE_MS, PCM_PAD_S = 30.0, 10.0, 300, 0.05

N_FFT, HOP, EPS, BLOCK_FRAMES = 512, 256, 1e-20, 65_536
FLATNESS_MAX, NCC_MIN, FLUX_MIN, PEAK_RATIO, PEAK_GAP_S = 0.74, 0.26, 0.02, 0.85, 0.5
MIN_FRAMES = 3  # shorter runs are chance: about 0.3% of white-noise frames pass both the flatness and coherence gates
MAX_QUERY_FRAMES = 4096
# One request transcribes up to `STT_WINDOWS` windows, and reads the one before and the one after them to find secrets that
# run across. A window ends in the longest pause of its last `STT_SEEK_S`, if there is one.
STT_WINDOW_S, STT_SEEK_S, STT_WINDOWS, STT_LEAST_S = 25.0, 2.0, 3, 0.1
# Windows of which all that was said is known. One that gave no text for its sound is not, nor `audio_gap`: some of its sound could
# not be read, and nobody knows what was said there.
SCANNED = ("ok", "no_speech")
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
    return f"media.v4:{hashlib.sha256(canonical_json([limits, audio, versions])).hexdigest()[:16]}"


def stt_spec() -> str:
    """Identifies what a transcript depends on, apart from `extractor_spec`: another model makes only transcripts obsolete."""
    return _moonshine.stt_spec(STT_WINDOW_S, STT_SEEK_S, STT_LEAST_S, SCANNED, N_FFT, HOP, EPS, FLATNESS_MAX, NCC_MIN, FLUX_MIN, MIN_FRAMES)


def video_stt_spec(audio_stream: int | None, origin_us: int, base: str | None = None) -> str:
    """As `stt_spec`, which is `base`, for the sound of a video: also which of its streams, from which moment its times count, and how
    it is made into samples."""
    made = [base or stt_spec(), audio_stream, origin_us, temporal.RESAMPLING, temporal.JITTER_S, temporal.EDGE_S, PCM_SETTLE_MS]
    return "video_stt.v1:" + _sha(canonical_json(made))[:16]


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _observation(modality: str, locator: str, *, metadata: dict[str, Any] | None = None, **fields: Any) -> dict[str, Any]:
    return {"modality": modality, "locator": locator, "extractor_spec": extractor_spec(), "text_excerpt": "",
            "semantic_objects": [], "acoustic_occurrences": [], "render_png_sha256": None,
            "metadata": {"trust_tier": TRUST_TIER, **(metadata or {})}, **fields}


def _visible(text: str) -> str:
    """Control and invisible characters as escapes, so untrusted text cannot act on whatever displays it."""
    return "".join(c if c.isprintable() or c in "\n\t" else c.encode("unicode_escape").decode() for c in text)


def _blank_together(texts: list[str]) -> list[tuple[str, int]]:
    """As `redact_together`, but what is left is exactly as it was, to be searched again: an escape could hide a secret."""
    parts = [text.encode("utf-8", "replace") for text in texts]
    whole = b"\n".join(parts)
    spans = secret_spans(whole)
    safe = redact_visual_text(whole.decode("utf-8"))[0].encode("utf-8") if spans else whole  # same length
    out, start = [], 0
    for part in parts:
        end = start + len(part)
        hits = sum(a < end and start < b for a, b in spans) or int(safe[start:end] != part)
        out.append((safe[start:end].decode("utf-8"), hits))
        start = end + 1
    return out


def redact_together(texts: list[str]) -> list[tuple[str, int]]:
    """`(safe text, secrets blanked)` for each text. All are scanned as one document, so a secret that runs from one
    into the next is still found."""
    return [(_visible(text), hits) for text, hits in _blank_together(texts)]


# --- Text recognition --------------------------------------------------------------------------------------------------
def ocr_records(output: Any) -> list[tuple[list[list[float]], str, float]]:
    """`(box, text, score)` for each line, from what either package returns: `(lines or None, times)` or an object with
    `boxes`, `txts` and `scores`. Any other shape raises, because an answer not understood is not an empty page, and so does a box
    of less than four points or a number that is not finite, however sure the line is: nobody can say where it was read."""
    if isinstance(output, tuple):
        lines, _ = output
        rows = [] if lines is None else lines
    elif output.boxes is None and output.txts is None:
        rows = []
    else:
        rows = zip(output.boxes, output.txts, output.scores, strict=True)
    lines = [([[float(x), float(y)] for x, y in box], str(text), float(score)) for box, text, score in rows]
    if any(len(box) < 4 or not all(map(math.isfinite, (score, *itertools.chain(*box)))) for box, _, score in lines):
        raise ValueError("a line without a place or a score")
    return lines


def ocr_texts(output: Any) -> list[str]:
    """Every text that can be made out in an answer that `ocr_records` does not understand, such as one with a malformed box: it is
    told to nobody, but a secret in it counts."""
    rows, texts = output[0] if isinstance(output, tuple) and output else getattr(output, "txts", None), []
    try:
        for row in () if rows is None else rows:
            with contextlib.suppress(Exception):  # one bad line must not hide the others
                texts.append(row if isinstance(row, str) else next(part for part in (*row[1:2], *row) if isinstance(part, str)))
    except Exception:  # noqa: BLE001 - what came before it still counts
        pass
    return texts


def _unread(lines: list[tuple[list[list[float]], str, float]], size: tuple[int, int]) -> Unread | None:
    """Where in a picture of this size nothing sure was read, and where sure lines stand. None if an unsure place cannot be told."""
    places, keep = [], []
    for box, text, score in lines:
        sure = bool(text.strip() and score >= MIN_LINE_SCORE)
        (left, right), (top, bottom) = ((min(at), max(at)) for at in zip(*box))
        if not (0 <= left < right <= size[0] and 0 <= top < bottom <= size[1]):
            if not sure:
                return None
            continue
        (keep if sure else places).append((math.floor(left), math.floor(top), math.ceil(right), math.ceil(bottom)))
    return Unread(tuple(places), tuple(keep)) if places else None


class Recognizer:
    """Collects rasters while the cheap work runs, then reads them until the deadline. Identical rasters, such as a
    logo repeated on every page, are read once. One for a `sheet` is faster and keeps in `unsure`, which must not leave this process, all that
    may be written in a raster that was not read completely, and where: it is only for its few small tiles."""

    def __init__(self, deadline: float, *, sheet: bool = False):
        self.deadline, self.sheet, self.engine, self.missing = deadline, sheet, None, None
        self.waiting: list[tuple[dict[str, Any], bytes]] = []
        self.held, self.slowest, self.measured, self.texts = 0, RASTER_S, False, {}
        self.unsure: dict[str, tuple[str, Unread | None]] = {}

    def ready(self) -> bool:
        if self.engine is None and self.missing is None:
            try:
                self.engine = self._load()
            except ImportError:
                self.missing = "unavailable"
            except Exception:  # noqa: BLE001 - e.g. a damaged model file
                self.missing = "failed"
        return self.engine is not None

    def _load(self) -> Any:
        """The installed package's engine, set to return also the lines it is unsure of, which it would drop silently."""
        if (backend := ocr_backend()) is None:
            raise ImportError("no text recognition is installed")
        import onnxruntime as ort
        plain, name, sessions = ort.SessionOptions, backend[0].replace("-", "_"), itertools.count()

        def lean() -> Any:  # RapidOCR builds its own sessions, and not every version lets a caller set threads
            options = plain()
            options.enable_cpu_mem_arena = False
            options.enable_mem_pattern = self.sheet and next(sessions) > 0  # not the first, which finds the lines: it needs most memory and gains no time
            options.intra_op_num_threads = options.inter_op_num_threads = 1
            options.add_session_config_entry("session.intra_op.allow_spinning", "0")
            return options

        def put(old: Any, new: Any) -> None:  # also where the package has taken it by its name, which it does once per process
            for module in (ort, *(module for at, module in [*sys.modules.items()] if at.partition(".")[0] == name)):
                try:  # only what it holds already: a lazy module may import on any other access, and that may fail
                    held = object.__getattribute__(module, "__dict__")
                except AttributeError:  # `None`, which stands for a module that may not be imported
                    continue
                if held.get("SessionOptions") is old:
                    held["SessionOptions"] = new

        try:
            put(plain, lean)
            package = import_module(name)
            import cv2
            cv2.setNumThreads(THREADS)
            if name == "rapidocr":
                engine = package.RapidOCR(params={"Global.text_score": 0.0})
            else:
                engine = package.RapidOCR()
                engine.text_score = 0.0
                steps = getattr(getattr(engine, "text_detector", None), "preprocess_op", None)
                if self.sheet and isinstance(steps, list):  # else two more copies of what it is given are held while it finds the lines
                    steps.append(lambda made: iter([np.ascontiguousarray(made[0]), *made[1:]]))
            if self.sheet and hasattr(rec := getattr(engine, "text_recognizer", None) or getattr(engine, "text_rec", None), "rec_batch_num"):
                rec.rec_batch_num = 1
            return engine
        finally:
            put(lean, plain)

    def add(self, observation: dict[str, Any], image: Any) -> None:
        """Queue the bounded RGB image of a whole page, picture or frame. `render_png_sha256` identifies exactly
        the pixels that were inspected."""
        data = _png(image)
        observation["render_png_sha256"] = _sha(data)
        observation["metadata"]["ocr_status"] = "deferred"
        if self.held + len(data) <= MAX_HELD_PNG_BYTES:
            self.held += len(data)
            self.waiting.append((observation, data))

    def run(self, first: int = 0, check: Callable[[], None] = lambda: None) -> None:
        """Read what waits, from the `first` on. `check` is called around each reading, and what it raises ends this."""
        from PIL import Image
        waiting, self.waiting = self.waiting[first:], self.waiting[:first]
        for observation, data in waiting:
            key = observation["render_png_sha256"]
            if key not in self.texts:
                start = time.monotonic()
                if start + self.slowest >= self.deadline:
                    continue
                check()
                output = None
                try:
                    pixels = np.asarray(Image.open(io.BytesIO(data), formats=["PNG"]).convert("RGB"))
                    output = self.engine(pixels[:, :, ::-1].copy())  # the models expect BGR
                    lines = ocr_records(output)
                    read = [text for _, text, score in lines if text.strip() and score >= MIN_LINE_SCORE]
                    if self.sheet and len(read) < len(lines):
                        self.unsure[key] = unicodedata.normalize("NFKC", "\n".join(text for _, text, _ in lines)), _unread(lines, pixels.shape[1::-1])
                    # Full-width punctuation is a common misreading, and would hide `password:` from the redactor.
                    self.texts[key] = ("ok" if len(read) == len(lines) else "partial",
                                       unicodedata.normalize("NFKC", "\n".join(read)))
                except Exception:  # noqa: BLE001 - one unreadable raster must not cost the others
                    self.texts[key] = "failed", unicodedata.normalize("NFKC", "\n".join(ocr_texts(output)))
                elapsed = time.monotonic() - start
                self.slowest = elapsed if self.sheet and not self.measured else max(self.slowest, elapsed)
                self.measured = True
                check()
            observation["metadata"]["ocr_status"], observation["text_excerpt"] = self.texts[key]


def _png(image: Any) -> bytes:
    """A picture in the one way in which it is digested, so that the same pixels always have the same digest."""
    png = io.BytesIO()
    image.save(png, "PNG", optimize=False, compress_level=6)
    return png.getvalue()


def _finish_text(observations: list[dict[str, Any]]) -> None:
    """Blank secrets across everything recognized in one source, then cut each text to its excerpt. Only here is a picture
    called inspected, and only if all of it was read. What was made out in one that failed is searched too, but not kept."""
    for about in (o["metadata"] for o in observations if "ocr_status" in o["metadata"]):
        about["pixels_inspected"] = about["full_page_inspected"] = about["ocr_status"] == "ok"
    read = [o for o in observations if o["metadata"].get("ocr_status") in ("ok", "partial")]
    found = _blank_together([o["text_excerpt"] for o in read])
    failed = [o for o in observations if o["metadata"].get("ocr_status") == "failed" and o["text_excerpt"]]
    if failed:  # once without what they hold and once with it: neither may hide what the other finds
        both = [o for o in observations if any(o is one for one in (*read, *failed))]  # in the order of the source
        wider = {id(o): told for o, told in zip(both, _blank_together([o["text_excerpt"] for o in both]))}
        either = lambda a, b: bytes(x if x == y else 32 for x, y in zip(a.encode(), b.encode())).decode()  # of the same length: what one blanked is a space
        found = [(either(text, wider[id(o)][0]), max(hits, wider[id(o)][1])) for o, (text, hits) in zip(read, found)]
        for observation in failed:
            observation["text_excerpt"] = ""
            if hits := wider[id(observation)][1]:
                observation["metadata"]["secret_hits"] = hits
    for observation, (text, hits) in zip(read, found):
        text, limit = _visible(text), KEYFRAME_EXCERPT if observation["modality"] == "video_keyframe" else MAX_EXCERPT_CHARS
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


class Bounded:
    """An open video of which nothing beyond the `size` bytes that it was admitted with is ever read, and at most `VIDEO_READ_BYTES` at
    a time, whatever is asked for. It ends there only if the file still does: one that has grown or was cut short is `stale_source`."""

    def __init__(self, stream: BinaryIO, size: int):
        # Without the buffer of the file object, which reads ahead, and gives again what it holds though the file was written to since.
        self.stream, self.size = getattr(stream, "raw", stream), size
        self.tell = self.stream.tell

    def seek(self, offset: int, whence: int = os.SEEK_SET) -> int:
        base = {os.SEEK_SET: 0, os.SEEK_CUR: self.tell(), os.SEEK_END: self.size}[whence]
        return self.stream.seek(min(base + offset, self.size))

    def check_size(self) -> None:
        if os.fstat(self.stream.fileno()).st_size != self.size:
            raise Refused("stale_source")

    def read(self, size: int | None = -1) -> bytes:
        left = max(0, self.size - self.tell())
        most = min(left, VIDEO_READ_BYTES if size is None or size < 0 else size, VIDEO_READ_BYTES)
        data = self.stream.read(most) if most else b""
        if not data and size != 0:  # the end of what was admitted, or of a file that is shorter now
            self.check_size()
            if left:
                raise Refused("stale_source")
        return data


class Envelope:
    """How much this process has grown since a video was opened. More than `MAX_CLIP_BYTES`, or not to be told, ends it."""

    def __init__(self) -> None:
        self.base, self.next = ram_guard.process_rss_bytes(), 0.0

    def check(self, now: bool = True) -> None:
        if not now and time.monotonic() < self.next:
            return
        self.next, held = time.monotonic() + 0.05, ram_guard.process_rss_bytes()
        if self.base is None or held is None or held - self.base > MAX_CLIP_BYTES:
            raise Refused("memory_budget_exceeded")


@contextlib.contextmanager
def open_source(task: dict[str, Any]) -> Iterator[Bounded]:
    """An open handle on exactly the video and the bytes asked for, digested a part at a time and never held whole. No link leads
    to it. Both are looked at again at the end, also after a failure, and its place once more after each digest, so that nothing that
    was read from another file, or from one that was written to meanwhile, gets out, and no failure to read it is put down to this one."""
    path = Path(task["path"])
    custody = path, Path(task.get("corpus_root") or path.parent), (Path(task["index_dir"]),) if task.get("index_dir") else ()

    def bound() -> None:
        chunk._verify_scanned_handle(chunk._canonical_handle_path(stream.fileno()), *custody)
        # Windows lets nobody put another file in the place of an open one, and may number its volumes in two ways.
        if os.name != "nt" and not os.path.samestat(os.fstat(stream.fileno()), os.stat(path, follow_symlinks=False)):
            raise Refused("stale_source")

    def check() -> None:
        bound()
        source.check_size()
        source.seek(0)
        digest = hashlib.sha256()
        while part := source.read():  # all of it, for it is refused if it does not end where it did
            digest.update(part)
        if digest.hexdigest() != task["raw_sha256"]:
            raise Refused("stale_source")
        bound()  # another file may have been put in its place while this one was digested
        source.seek(0)

    try:
        if _moonshine._safe_local_path(path) is None:
            raise Refused("network_path")
        stream, about, _ = chunk._open_handle_bound(path)
        with stream:
            source = Bounded(stream, about.st_size)
            if about.st_size > MAX_VIDEO_BYTES:
                raise Refused("input_too_large")
            check()
            try:
                yield source
            finally:
                check()
    except chunk.CustodyViolationError as exc:
        raise Refused("stale_source", "it is not the file that was listed") from exc
    except OSError as exc:
        raise Refused("failed" if type(exc).__module__.startswith("av") else "unreadable", type(exc).__name__) from exc


class Work:
    """What may still be decoded for somebody who waits. More than that, or going on after `deadline`, ends it: `Refused`."""

    def __init__(self, deadline: float):
        self.deadline, self.frames, self.preroll_ms = deadline, MAX_DECODED_FRAMES, MAX_PREROLL_MS

    def take(self, frames: int = 0, preroll_ms: int = 0) -> None:
        if time.monotonic() >= self.deadline:
            raise Refused("deferred")
        self.frames, self.preroll_ms = self.frames - frames, self.preroll_ms - preroll_ms
        if self.frames < 0 or self.preroll_ms < 0:
            raise Refused("visual_decode_limit")


@lru_cache(maxsize=4)
def _forgives_metadata(opener: Callable[..., Any]) -> bool:
    """Whether this version of `av.open` can be told to pass over labels that are no valid text. Not every one can."""
    try:
        option = signature(opener).parameters.get("metadata_errors")
    except (TypeError, ValueError):  # it does not say what it takes
        return False
    return option is not None and option.kind in (option.POSITIONAL_OR_KEYWORD, option.KEYWORD_ONLY)


class Video:
    """A video being decoded from an open handle, with one thread. All times are in milliseconds from the first moment of its
    first video or audio stream, so that a stream that begins later keeps its distance."""

    def __init__(self, handle: Bounded, source_id: str, envelope: Envelope | None = None):
        # Naming the container keeps the library from guessing one, such as a playlist, that opens other files.
        self.format = {".mp4": "mp4", ".mkv": "matroska", ".webm": "matroska"}.get(Path(source_id).suffix.lower())
        if self.format is None:
            raise Refused("unsupported_video")
        self.handle, self.container, self.envelope, self.admitted = handle, None, envelope or Envelope(), None
        self.work: Work | None = None  # counts the pictures that are decoded, if there is a limit to them
        self.lasting: int | None = None  # how long the file says the picture that `frames` gave last is shown, in its time base
        self.sound_read: Fraction | None = None  # up to which second the file was seen to hold sound, whether or not it can be decoded
        self.rewind()
        streams = [s for s in (self.picture, self.sound) if s is not None]
        begins = [s.start_time * s.time_base for s in streams if s.start_time is not None]
        if not begins:
            begins = [p.pts * p.time_base for p in itertools.islice(self.container.demux(streams), 256) if p.pts is not None]
            self.rewind()
        self.origin: Fraction = min(begins, default=Fraction(0))
        size = self.picture.codec_context.width * self.picture.codec_context.height
        if not 0 < size <= MAX_INPUT_PIXELS:
            raise Refused("visual_input_too_large", f"{size} pixels")
        if (self.declared_ms or 0) > MAX_VIDEO_MS:
            raise Refused("video_too_long")
        codec = self.picture.codec_context
        self.admit(codec.width, codec.height, codec.format)

    def rewind(self) -> None:
        import av
        self.close()
        self.handle.seek(0)
        forgiving = {"metadata_errors": "ignore"} if _forgives_metadata(av.open) else {}
        self.container = av.open(self.handle, format=self.format, **forgiving)
        if not self.container.streams.video:
            raise Refused("no_video_stream")
        self.picture = self.container.streams.video[0]
        self.sound = next(iter(self.container.streams.audio), None)
        codec = self.picture.codec_context
        codec.options = {"max_pixels": str(MAX_INPUT_PIXELS)}  # also holds if the size changes mid-stream
        codec.thread_count = THREADS
        if self.sound is not None:
            self.sound.codec_context.thread_count = THREADS

    def close(self) -> None:
        if self.container is not None:
            self.container.close()
            self.container = self.picture = self.sound = None  # a stream that is still held keeps the pictures of its decoder

    @property
    def origin_us(self) -> int:
        return round(self.origin * 1_000_000)

    def ms(self, pts: int, base: Fraction) -> int:
        return round(1000 * (pts * base - self.origin))

    def span_ms(self, stream: Any) -> tuple[int, int | None]:
        """When a stream begins, and when it ends if the file says so."""
        begin = self.ms(stream.start_time, stream.time_base) if stream.start_time is not None else 0
        return begin, begin + round(1000 * stream.duration * stream.time_base) if stream.duration else None

    @property
    def declared_ms(self) -> int | None:
        """How long the video is by its own account."""
        ends = [end for s in (self.picture, self.sound) if s is not None and (end := self.span_ms(s)[1]) is not None]
        if ends or not self.container.duration:
            return max(ends, default=None)
        # A Matroska file counts its length from zero, wherever its first frame is.
        return round(self.container.duration / 1000 - (1000 * self.origin if self.format == "matroska" else 0))

    def admit(self, width: int, height: int, form: Any) -> None:
        """Refuse pictures of which a decoder could not hold as many as it needs. They may become larger in the middle."""
        shape = width, height, form.name if form else ""
        if shape != self.admitted:
            bits = form.padded_bits_per_pixel if form else 12  # padded: a number of more than 8 bits takes two bytes
            if width * height * bits // 8 * DECODER_PICTURES > MAX_DECODER_BYTES:
                raise Refused("decoder_memory_limit", f"{width}x{height} pixels at {bits} bits")
            self.admitted = shape

    def frames(self, sound: bool, from_ms: int) -> Iterator[tuple[Fraction, Any]]:
        """`(seconds, frame)` of everything that can be decoded of the sound or of the pictures, beginning with a frame at or
        before `from_ms` if there is one. What is damaged or has no time is left out. It may open the file anew: no stream that
        was taken from this object before may be used after."""
        import av
        index = (self.sound if sound else self.picture).index

        def decoded() -> Iterator[tuple[Fraction, Any]]:
            # By the time of a packet that is not shown yet, for not every version of the library tells it of the picture. None if two
            # packets claim the same time: nobody knows whose picture it is.
            lasting: dict[int, int | None] = {}
            for packet in self.container.demux(self.container.streams[index]):
                if sound and packet.pts is not None:
                    end = (packet.pts + (packet.duration or 0)) * packet.time_base - self.origin
                    self.sound_read = end if self.sound_read is None else max(self.sound_read, end)
                try:
                    found, damaged = packet.decode(), False
                except av.FFmpegError:
                    found, damaged = [], True
                if not sound and packet.pts is not None:
                    if packet.pts in lasting:
                        lasting[packet.pts] = None
                    elif not damaged:
                        lasting[packet.pts] = packet.duration
                        if len(lasting) > MAX_PENDING:
                            del lasting[next(iter(lasting))]
                if self.work is not None and not sound:
                    self.work.take(frames=max(1, len(found)))  # a packet without a picture is work too
                self.envelope.check(now=False)
                for frame in found:
                    if not sound:
                        self.admit(frame.width, frame.height, frame.format)
                        self.lasting = frame.duration if hasattr(frame, "duration") else lasting.get(frame.pts)
                        lasting.pop(frame.pts, None)
                    if frame.pts is not None and not frame.is_corrupt:
                        yield frame.pts * frame.time_base - self.origin, frame

        def land(at: int, stream: Any) -> tuple[Any, Any]:
            """The first frame after a jump to `at` by the index of `stream`, or of the container if None, and the others."""
            base = Fraction(1, av.time_base) if stream is None else stream.time_base
            self.container.seek(int((Fraction(at, 1000) + self.origin) / base), stream=stream)
            return next(found := decoded(), None), found

        reach = lambda first: first[0] * 1000 if first is not None and first[0] * 1000 <= from_ms else -math.inf
        for back in SEEK_BACK_MS:
            if (at := from_ms - back) <= 0:
                break
            stream = self.container.streams[index]
            try:
                first, found = land(at, stream)
                # Matroska often has an index of its pictures alone. Once some were read, a jump by the sound may then land at the
                # very beginning, and an hour of sound would be decoded to get here. The index of the container knows better.
                if sound and (near := reach(first)) < max(0, at - MAX_SEEK_SHORT_MS):
                    first = None  # wherever a jump that fails leaves off, it is not where that frame was
                    with contextlib.suppress(av.FFmpegError, OSError):
                        first, found = land(at, None)
                    if reach(first) < near:
                        first, found = land(at, stream)
            except (av.FFmpegError, OSError):
                break
            if first is not None and first[0] * 1000 <= from_ms:
                yield first
                yield from found
                return
        self.rewind()
        yield from decoded()


@contextlib.contextmanager
def open_video(task: dict[str, Any]) -> Iterator[Video]:
    with open_source(task) as handle:
        import av  # noqa: F401 - what it takes to load is not this video's
        video = Video(handle, task["source_id"], Envelope())
        try:
            yield video
            video.envelope.check()
        finally:
            video.close()


def read_video(task: dict[str, Any], result: dict[str, Any], ocr: Recognizer) -> None:
    with open_video(task) as video:
        if task.get("start_sample") is not None:
            read_video_speech(video, task, result, ocr.deadline)
        elif task.get("task_start_ms") is not None:
            read_slice(video, task, result, ocr.deadline)
        elif task.get("sheet") is not None:
            read_sheet(video, task, result, ocr)
        elif task.get("keyframe") is not None:
            read_keyframe(video, task, result, ocr.deadline)
        elif task.get("refine") is not None:
            left = REFINE_S if (until := task.get("refine_until_ms")) is None else min(REFINE_S, until / 1000 - time.time())
            read_closely(video, task, result, min(ocr.deadline, time.monotonic() + left))
        else:
            read_keyframes(video, result, ocr)


def _whole_ms(seconds: Fraction) -> int:
    """The millisecond in which a picture begins to be shown. The one way in which a moment of a picture is ever told, whether it is
    indexed, checked for secrets or shown: it is in a part of a video if, and only if, its exact time is."""
    return math.floor(seconds * 1000)


def _small(frame: Any) -> Any:
    """The RGB image of a picture of a video. It is made small while it is converted: it never exists as a whole RGB picture."""
    from PIL import Image
    ratio = min(1.0, KEYFRAME_EDGE / max(frame.width, frame.height))
    width, height = (max(1, round(edge * ratio)) for edge in (frame.width, frame.height))
    return Image.fromarray(frame.reformat(width=width, height=height, format="rgb24", interpolation="AREA").to_ndarray())


def read_keyframes(video: Video, result: dict[str, Any], ocr: Recognizer) -> None:
    """Up to `MAX_KEYFRAMES` keyframes spread over the video."""
    first, ready = len(ocr.waiting), ocr.ready()
    video.envelope.check()
    stream, container = video.picture, video.container
    stream.codec_context.skip_frame = "NONKEY"
    marks = sorted({p.pts for p in container.demux(stream) if p.is_keyframe and p.pts is not None})
    spread = {round(i * (len(marks) - 1) / (MAX_KEYFRAMES - 1)) for i in range(MAX_KEYFRAMES)} if marks else ()
    seen = set()
    try:
        for mark in (marks[i] for i in sorted(spread)):
            if time.monotonic() >= ocr.deadline:
                break
            container.seek(mark, stream=stream)
            frame = next(container.decode(stream), None)
            if frame is None or frame.pts is None or frame.pts in seen:
                continue
            seen.add(frame.pts)
            video.admit(frame.width, frame.height, frame.format)
            video.envelope.check()
            seconds = max(Fraction(0), frame.pts * stream.time_base - video.origin)
            observation = _observation("video_keyframe", video_at(_whole_ms(seconds)), metadata={
                "time_s": round(float(seconds), 6), "width": frame.width, "height": frame.height, "keyframes": len(marks)})
            result["observations"].append(observation)
            if ready:
                ocr.add(observation, _small(frame))
                video.envelope.check()
            else:
                observation["metadata"]["ocr_status"] = ocr.missing
    except Exception:
        del ocr.waiting[first:]  # nothing of a refused video is read later
        raise
    video.close()  # what the decoder holds is not needed to read them
    ocr.run(first, video.envelope.check)


def _shown_in(video: Video, start: int, end: int) -> Iterator[tuple[int, Any]]:
    """`(ms, frame)` of every picture that begins to be shown in `[start, end)`, in the order of their time and by nothing but their
    time. What had to be decoded before them is passed over, and how much that will be is known from the first of it."""
    last, begun = -1, False
    for seconds, frame in video.frames(False, start):
        at = _whole_ms(seconds)
        if not begun and at < start:
            video.work.take(preroll_ms=start - at)
        begun = True
        if at >= end:
            return
        if at >= start and at > last:
            last = at
            yield at, frame


def read_keyframe(video: Video, task: dict[str, Any], result: dict[str, Any], deadline: float) -> None:
    """The very picture that was read when the video was indexed, known by its time and its digest, or none."""
    at, digest = task["keyframe"]
    video.work = Work(min(deadline, time.monotonic() + SHEET_S))
    _, frame = next(_shown_in(video, at, at + 1), (at, None))
    if frame is None or not frame.key_frame:
        raise Refused("visual_keyframe_mismatch")
    image = _small(frame)
    if _sha(png := _png(image)) != digest:
        raise Refused("visual_keyframe_mismatch")
    if len(png) > MAX_PNG_BYTES:  # with fewer colours it would not be what was read
        raise Refused("visual_payload_too_large")
    result["keyframe"] = {"png_b64": base64.b64encode(png).decode("ascii"), "png_sha256": digest, "frame_ms": at, "width": image.width, "height": image.height}


def read_sheet(video: Video, task: dict[str, Any], result: dict[str, Any], ocr: Recognizer) -> None:
    """The first and the last picture of a part, the one in its middle, and between them, one from each ninth of it, those that differ
    most from the one before. Where one of the three differs from the one before far more than is usual in this part, the first that does is
    shown instead. Text is looked for in every tile exactly as it would be served, so that what was found is of nothing
    else, and all tiles are searched for secrets together, those that were read earlier by the text that was found in them then. Text of which
    recognition is not sure counts too when secrets are looked for, and is told to nobody."""
    (start, end), known = task["sheet"], dict(task.get("known_tiles") or {})
    sheet_ocr = Recognizer(min(ocr.deadline, time.monotonic() + SHEET_S), sheet=True)
    sheet_ocr.slowest = TILE_S
    video.work = Work(sheet_ocr.deadline)
    chosen: dict[int, tuple[float, int, Any, Any]] = {}  # which ninth -> (how much it differs, when, the picture, tiny)
    anchors: dict[int, tuple[float, int, Any, Any]] = {}  # the same of the first, the middle and the last picture
    changes: list[float] = []
    sample, step = [], 1  # every `step`th picture of the part, made small
    opening = turn = turned = None  # the first picture, and the one chosen from the first ninth: which one it is, and what it looks like
    final: tuple[float, int, Any, Any] | None = None
    before, middle = None, MAX_TILES // 2

    for at, frame in _shown_in(video, start, end):
        part = (at - start) * MAX_TILES // (end - start)
        tiny = frame.reformat(width=64, height=48, format="gray", interpolation="AREA").to_ndarray().astype(np.int16)
        if before is None:
            differs, opening = 0.0, tiny
        else:
            changes.append(differs := float(np.abs(tiny - before).mean()))
        before = tiny
        if len(changes) % step == 0:
            if len(sample) == MAX_SAMPLE:
                sample, step = sample[::2], 2 * step
            sample.append(tiny.astype(np.uint8))
        if (fresh := part not in chosen) or differs > chosen[part][0] + 1.0:
            chosen[part] = differs, at, _small(frame), tiny
            if part == 0:
                turn, turned = len(changes), tiny
            if fresh and part in (0, middle):
                anchors[part] = chosen[part]
        if part == MAX_TILES - 1:
            final = differs, at, frame, tiny
        video.envelope.check(now=False)
    if final is not None:
        anchors[MAX_TILES - 1] = final[0], final[1], _small(final[2]), final[3]
    usual = float(np.median(changes)) if changes else 0.0
    limit = usual + max(1.0, 6 * 1.4826 * float(np.median(np.abs(np.array(changes) - usual)))) if changes else math.inf

    def only_ends_a_flash() -> bool:
        """Whether the first picture is the unusual one, and the one chosen instead only looks as the part usually does. It does not if
        it is unusual too and is gone sooner than it took to come: then it is a flash between two scenes."""
        stays = 1 + next((i for i, change in enumerate(changes[turn:]) if change > limit), len(changes) - turn)
        usually = np.median(sample, axis=0)
        first, then = (float(np.abs(tiny - usually).mean()) for tiny in (opening, turned))
        return first > limit and then <= first / 2 and (then <= limit or stays >= turn)

    for part, anchor in anchors.items():
        if chosen[part][0] <= limit or part == 0 and only_ends_a_flash():
            chosen[part] = max(chosen[part][0], anchor[0]), *anchor[1:]
    same = lambda a, b: float((d := np.abs(b - a)).mean()) <= 0.75 and float(d.reshape(12, 4, 16, 4).mean(axis=(1, 3)).max()) <= 6.0
    runs: list[list[Any]] = []
    for _, (differs, at, image, tiny) in sorted(chosen.items()):
        if runs and differs <= 0.75 and same(runs[-1][3], tiny):
            runs[-1][1] = at
        else:
            runs.append([at, at, image, tiny])
    frames = []
    for first_ms, last_ms, image, _ in runs:
        if last_ms > first_ms:
            image.info["end_ms"] = last_ms
        frames.append((first_ms, image))
    times = [at for at, _ in frames]
    chosen, anchors, sample, runs = {}, {}, [], []
    final = frame = before = opening = turned = anchor = tiny = image = None
    video.close()  # what the decoder holds is not needed to read them, and there is no room for both
    result["tiles"], result["tile_texts"] = [], {}
    drawn: list[str] = []  # the digests of the tiles before anything in them was blacked out

    def inspect(tiles: list[str], shown: list[Any]) -> list[str | Unread | None]:
        max_w, max_h = tile_sizes_for(math.ceil(math.sqrt(len(times))), TILE_SIZES)[0]
        if len(shown) != len(times) or len(shown) > MAX_TILES or any(tile.width > max_w or tile.height > max_h - FOOTER_H for tile in shown):
            raise Refused("visual_input_malformed", "these are no tiles of a sheet")
        looked, ready = [], sheet_ocr.ready()
        video.envelope.check()
        drawn[:] = drawn or tiles
        for at, digest, tile in zip(times, tiles, shown):
            looked.append(seen := _observation("video_tile", video_at(at)))
            if digest in known:
                seen["text_excerpt"], seen["metadata"]["ocr_status"] = known[digest], "ok"
            elif ready:
                sheet_ocr.add(seen, tile)
            else:
                seen["metadata"]["ocr_status"] = sheet_ocr.missing
        sheet_ocr.run(check=video.envelope.check)
        unsure = [sheet_ocr.unsure.get(o["render_png_sha256"]) for o in looked]
        hidden = redact_together([u[0] if u else o["text_excerpt"] for o, u in zip(looked, unsure)])  # what is sure alone is looked at next
        exact = [o["text_excerpt"] for o in looked]
        _finish_text(looked)
        verdicts = ["secret" if hits or o["metadata"].get("secret_hits") else "clean" if o["metadata"]["pixels_inspected"] else u and u[1]
                    for o, u, (_, hits) in zip(looked, unsure, hidden)]
        # Only text that is exactly what was read may stand for the tile later: an escape in it could hide a secret that runs into the next.
        result["tile_texts"] = {digest: text for digest, verdict, o, text in zip(tiles, verdicts, looked, exact) if verdict == "clean"
                                and len(text) <= MAX_TILE_TEXT and o["text_excerpt"] == text}
        if time.monotonic() >= sheet_ocr.deadline:  # too late to vouch for any; what was read is remembered, and a secret stays one
            verdicts = [None if verdict == "clean" else verdict for verdict in verdicts]
        result["tiles"] = [[at, first if verdict == "secret" else digest, None if isinstance(verdict, Unread) else verdict]
                           for at, first, digest, verdict in zip(times, drawn, tiles, verdicts)]
        return verdicts

    sheet = render_video_contact_sheet(task["source_id"], frames, start, end, inspect,
                                       allow_uninspected_visual=task.get("allow_uninspected_visual") is True)
    shown = sheet.picture
    result["sheet"] = {"png_b64": base64.b64encode(shown.png).decode("ascii"), "layout": sheet.layout, "frame_ms": sheet.frame_ms,
                       **({"redacted_tiles": sheet.redacted} if sheet.redacted else {}),
                       **{k: getattr(shown, k) for k in ("png_sha256", "width", "height", "quantized", "pixels")}}


def read_closely(video: Video, task: dict[str, Any], result: dict[str, Any], deadline: float) -> None:
    """How the pictures of some parts move, in all of the picture or in a region of it. Parts that touch or lie close together are read in
    one go. A part that was not read to its end, for want of time or because too much would have to be decoded, is left out."""
    parts = {tuple(part): temporal.DenseTrack(task.get("region")) for part in task["refine"]}
    runs: list[list[int]] = []
    for start, end in sorted(parts):
        if runs and (start <= runs[-1][1] or end - runs[-1][0] <= ONE_PASS_MS):
            runs[-1][1] = max(runs[-1][1], end)
        else:
            runs.append([start, end])
    result["refined"], video.work = [], Work(deadline)
    for start, end in runs:
        inside, reached = [(part, track) for part, track in parts.items() if start <= part[0] and part[1] <= end], start
        try:
            for at, frame in _shown_in(video, start, end):
                reached = at
                if wanted := [track for (a, b), track in inside if a <= at < b and track.wants(at)]:
                    light = frame.reformat(width=temporal.TINY[1], height=temporal.TINY[0], format="gray", interpolation="AREA").to_ndarray().astype(np.float32)
                    for track in wanted:
                        track.add(at, light)
            reached = end
        except Refused as exc:
            if exc.reason not in ("deferred", "visual_decode_limit"):
                raise
        result["refined"] += [{"start_ms": a, "end_ms": b, **track.result()} for (a, b), track in inside if b <= reached]
        if reached < end:
            return


def _missing(rows: np.ndarray, missing: np.ndarray, reason: str) -> list[list[Any]]:
    """Flag the rows in which a stream was to have something and nothing was read, and list them as spans of time."""
    rows["flags"][missing] |= temporal.FLAG_GAP
    ends = rows["start_ms"].astype(np.int64) + rows["duration_ms"]
    return [[int(rows["start_ms"][a]), int(ends[b - 1]), reason] for a, b in temporal._runs(missing)]


def read_slice(video: Video, task: dict[str, Any], result: dict[str, Any], deadline: float) -> None:
    """Measure the seconds from `task_start_ms` on. The end of the video is where nothing more could be decoded, whatever its
    header says; what the header promises beyond that is a gap. A second in which no picture begins is no gap if the file says that the
    one before is shown for all of it, but nothing is measured there. If time runs out, only whole seconds that were seen count."""
    from av.video.reformatter import VideoReformatter

    start, spec = task["task_start_ms"], temporal.temporal_spec()
    end, begun = start + task.get("slice_ms", VIDEO_SLICE_MS), time.monotonic()
    before = np.zeros(0, temporal.TEMPORAL_ROW_V1)
    identity = [task[k] for k in ("source_id", "occurrence_id", "raw_sha256")]
    if task.get("context"):
        try:
            before = np.concatenate([temporal.load_reference(task["shard_dir"], identity, spec, s) for s in task["context"]])
        except temporal.TemporalError as exc:
            raise Refused("shard_redirected" if exc.reason == "shard_redirected" else "shard_invalid", exc.reason) from exc
        before = before[(before["start_ms"] >= start - temporal.BASE_MAX * 1000) & (before["start_ms"] < start)]

    # The pictures. Those a little before the first second are only what its first one is compared with.
    track, scale, stop = temporal.VisualTrack(start), VideoReformatter(), begun + VISUAL_SHARE * (deadline - begun)
    last, shown, late, over = None, 40, False, True
    until, holds = None, []  # when the last picture ends by its own account; `(from, to)` of those shown beyond the second they begin in

    def held(to: int) -> None:
        if until is not None and (to := min(until, to)) // 1000 > last // 1000:
            holds.append((last, to))

    for seconds, frame in video.frames(False, max(0, start - HOLD_PREROLL_MS)):
        at = max(0, round(seconds * 1000))
        if time.monotonic() >= stop:
            end, late = min(end, at // 1000 * 1000), True
            if end <= start:
                raise Refused("deferred")
        if at >= end:
            over = False
            break
        if last is not None and at <= last:
            continue  # its time runs backwards: there is no place for it
        held(at)
        lasting = video.lasting or 0
        until = min(MAX_VIDEO_MS, round(1000 * (seconds + lasting * video.picture.time_base)))
        until = until if lasting > 0 and until > at else None
        last, shown = at, shown if last is None else min(1000, at - last)
        if at >= start - temporal.MAX_PAIR_MS and any(wanted := track.wants(at)):
            size = lambda *edges: scale.reformat(frame, *edges, format="rgb24", interpolation="AREA").to_ndarray()
            ratio = min(1.0, temporal.LOOK_EDGE / max(frame.width, frame.height))
            look = size(*(max(1, round(edge * ratio)) for edge in (frame.width, frame.height))) if wanted[1] else None
            track.add(at, size(*temporal.TINY[::-1]), look)
    held(end)
    over = over and (until or 0) <= end  # what is still shown at the end of this slice goes on in the next one
    promised = video.span_ms(video.picture)[1] or 0  # if the last picture does not say how long it is shown, the header may
    pictures_end = 0 if last is None else min(end, until or (promised if last < promised <= last + 1000 else last + shown))

    # The sound of the same seconds, and as much around them as it takes to judge the first and the last of them.
    pcm, sound_end, edge = None, 0, end * 16
    if video.sound is not None:
        pcm = VideoPcm(video, deadline=deadline)
        first = max(0, start * 16 - temporal.CONTEXT_ROWS * temporal.RATE)
        sound, covered = pcm.read(first, edge + (temporal.AHEAD + 4) * temporal.HOP)
        over = over and pcm.over and pcm.last <= edge + PCM_PAD_S * temporal.RATE
        heard = np.flatnonzero(covered[:edge - first])
        sound_end = -(-(first + int(heard[-1]) + 1) // 16) if heard.size else 0

    complete, declared = over and not late, video.declared_ms or 0
    seen_until = min(end, max(start, pictures_end, sound_end)) if complete else end
    gaps: list[list[Any]] = []
    shard = None
    if seen_until > start:
        rows = temporal.empty_rows(start, seen_until)
        track.fill(rows)
        starts = rows["start_ms"].astype(np.int64)
        ends = starts + rows["duration_ms"]
        begins, stops = video.span_ms(video.picture)
        stops = stops or (pictures_end if over else end)
        unseen = (rows["sample_counts"][:, 0] == 0) & (starts >= begins) & (ends <= stops)
        for a, b in holds:
            unseen &= (starts < a) | (ends > b)
        gaps += _missing(rows, unseen, "no_video")
        if pcm is not None:
            temporal.fill_acoustic(rows, sound, covered, first)
            absent = np.concatenate([[0], np.cumsum(pcm.missing(first, covered))])
            a, b = (np.clip(at * 16 - first, 0, covered.size) for at in (starts, ends))
            gaps += _missing(rows, absent[b] > absent[a], "no_audio")
        temporal.fill_cross_modal(rows, before)
        if folder := task.get("shard_dir"):
            shard = temporal.save_temporal_shard(folder, identity, spec, rows, start, seen_until)
        else:
            data = temporal.encode_shard(rows)
            shard = temporal.shard_reference(rows, data, start, seen_until)
            result["shard_b64"] = base64.b64encode(data).decode("ascii")
    until = seen_until
    if complete and declared > seen_until + 1000:
        gaps.append([seen_until, declared, "missing"])
        until = declared
    # Transcribing can begin at once if the file says how much sound there is, else when all of it was found.
    promised = video.span_ms(video.sound)[1] if video.sound is not None else 0
    samples = max((promised or 0) * 16, (sound_end * 16 or (0 if promised else until * 16)) if complete else 0) if pcm else 0
    result.update(schema=temporal.SCHEMA, temporal_spec=spec, task_start_ms=start, complete_until_ms=until, complete=complete,
                  duration_ms=until if complete else max(until, declared), origin_us=video.origin_us,
                  video_stream=video.picture.index, audio_stream=video.sound.index if video.sound is not None else None,
                  shard=shard, gaps=sorted(gaps), stt_rate=temporal.RATE, stt_samples=samples)


# --- Audio ------------------------------------------------------------------------------------------------------------
class PcmSource(Protocol):
    """Mono sound that can be read a part at a time: a WAV file, the sound of a video, or a part of either."""
    rate: int

    @property
    def samples(self) -> int: ...

    def mono_slice(self, start: int, stop: int) -> np.ndarray:
        """The samples from `start` to `stop`, or to the end if that is earlier."""


class Part(NamedTuple):
    """The first `samples` samples of `whole` from `start` on."""
    whole: PcmSource
    start: int
    samples: int

    @property
    def rate(self) -> int:
        return self.whole.rate

    def mono_slice(self, start: int, stop: int) -> np.ndarray:
        return self.whole.mono_slice(self.start + start, self.start + min(stop, self.samples))


def frame_count(pcm: PcmSource) -> int:
    return 1 + (pcm.samples - N_FFT) // HOP if pcm.samples >= N_FFT else 0


class Wav(NamedTuple):
    pcm: memoryview
    channels: int
    rate: int
    width: int  # bytes per sample

    @property
    def samples(self) -> int:
        return len(self.pcm) // (self.channels * self.width)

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


class VideoPcm:
    """The sound of a video as mono samples at `temporal.RATE`, counted from the first moment of the video, so that a sample
    number is a time. It is decoded in order as it is asked for, and only the last `PCM_KEEP_S` that were asked for are kept.
    Where nothing was decoded, or no number, it reads as zeros, and `missing` tells where that was not to be expected."""
    rate = temporal.RATE

    def __init__(self, video: Video, *, samples: int | None = None, deadline: float = math.inf):
        self.video, self.deadline = video, deadline
        self.begins, self.ends = (at * 16 if at is not None else None for at in video.span_ms(video.sound))
        self.samples = samples if samples is not None else self.ends or 16 * (video.declared_ms or 0)
        self.kept: deque[tuple[int, np.ndarray]] = deque()
        self.blocks: Iterator[tuple[int, np.ndarray]] | None = None
        self.low = self.last = 0  # decoded from here, up to here
        self.heard: int | None = None  # where the last sound ends that was really decoded on the way
        self.over = False  # is there nothing after `last`

    def _decode(self, from_ms: int) -> Iterator[tuple[int, np.ndarray]]:
        """`(first sample, samples)` in blocks. The time of a frame is believed over the count of samples only once they differ
        by more than `temporal.JITTER_S`: many files round it. Then what lies between two blocks is a hole. A sample that is no
        finite number stays NaN."""
        import av

        def resampler() -> Any:
            return av.AudioResampler(format="fltp", layout="mono", rate=self.rate)

        make, at, start, held, size = resampler(), None, 0, [], 0

        def take(out: Any) -> None:
            nonlocal size, at
            for part in out:
                x = part.to_ndarray().reshape(-1)
                x = np.where(np.isfinite(x), np.clip(x, -1, 1), np.nan).astype(np.float32)
                held.append(x)
                size, at = size + x.size, at + x.size

        def flush() -> Iterator[tuple[int, np.ndarray]]:
            nonlocal held, size, start
            if size:
                yield start, np.concatenate(held)
            held, size, start = [], 0, at

        # What the resampler still holds of the frames given to it does not count as drift.
        given = Fraction(0)
        for seconds, frame in self.video.frames(True, from_ms):
            if time.monotonic() >= self.deadline:
                raise Refused("deferred")
            if at is None or abs(seconds - given) > temporal.JITTER_S:
                if at is not None:
                    take(make.resample(None))
                    yield from flush()
                    make = resampler()
                at = start = round(seconds * self.rate)
                given = seconds
            given += Fraction(frame.samples, frame.sample_rate)
            frame.pts = None  # the resampler is not to correct what is corrected here
            try:
                take(make.resample(frame))
            except ValueError:  # the format changed in the middle
                take(make.resample(None))
                make = resampler()
                take(make.resample(frame))
            if size >= self.rate:
                yield from flush()
        if at is not None:
            take(make.resample(None))
            yield from flush()

    def read(self, start: int, stop: int) -> tuple[np.ndarray, np.ndarray]:
        """The samples from `start` to `stop`, and which of them were decoded. What was decoded before the first sample ever asked
        for is let go of at once, for decoding may have had to begin long before it."""
        if self.blocks is None or start < self.low or start > self.last + PCM_JUMP_S * self.rate and not self.over:
            from_ms = max(0, start // 16 - PCM_SETTLE_MS)
            self.kept.clear()
            self.blocks, self.low, self.last, self.over, self.heard = self._decode(from_ms), start, start, False, None
        while not self.over and self.last < stop:
            if (block := next(self.blocks, None)) is None:
                self.over = True
            else:
                self.heard = max(self.heard or 0, block[0] + block[1].size)
                self.last = max(self.last, self.heard)
                if block[0] + block[1].size > self.low:
                    self.kept.append(block)
            self._let_go(start)
        self._let_go(start)
        out, covered = np.zeros(stop - start, np.float32), np.zeros(stop - start, bool)
        for at, x in self.kept:
            a, b = max(at, start), min(at + x.size, stop)
            if a < b:
                known = np.isfinite(x[a - at:b - at])
                out[a - start:b - start][known] = x[a - at:b - at][known]
                covered[a - start:b - start] |= known
        return out, covered

    def _let_go(self, start: int) -> None:
        while self.kept and self.kept[0][0] + self.kept[0][1].size < start - PCM_KEEP_S * self.rate:
            at, x = self.kept.popleft()
            self.low = max(self.low, at + x.size)

    def mono_slice(self, start: int, stop: int) -> np.ndarray:
        return self.read(start, max(start, min(stop, self.samples)))[0]

    def missing(self, start: int, covered: np.ndarray) -> np.ndarray:
        """Which samples from `start` on were to be there, of those that `read` said were not `covered`. Where the stream begins and
        where it ends up to `temporal.EDGE_S` may be absent, but nowhere between. If the file does not say where it ends, that is
        only known once all of it was read and some of it decoded. Where none was, all of it is missing."""
        out, edge, at = ~covered, int(temporal.EDGE_S * self.rate), lambda sample: min(max(0, sample - start), covered.size)
        out[:at(self.begins)] = False
        lead = slice(at(self.begins), at(self.begins + edge))
        if covered[lead].any():
            out[lead][:int(covered[lead].argmax())] = False
        done = self.over and self.heard is not None
        ends = self.ends or (max(self.heard, round((self.video.sound_read or 0) * self.rate)) if done else None)
        if ends is not None:
            out[at(ends):] = False
            if done and ends - self.heard <= edge:
                out[at(self.heard):] = False
        return out

    def torn(self, start: int, stop: int) -> bool:
        """Whether any sound from `start` to `stop` could not be read."""
        return bool(self.missing(start, self.read(start, stop)[1]).any())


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


def _spectra(wav: PcmSource) -> Iterator[tuple[int, np.ndarray, np.ndarray, np.ndarray]]:
    """`(first frame, shape, flatness, valid)` in blocks of at most `BLOCK_FRAMES` samples. A row of `shape` is a power
    spectrum minus its mean, scaled to length 1, so loudness cancels; a frame without any shape is not `valid`."""
    window, step = np.hanning(N_FFT), (BLOCK_FRAMES - N_FFT) // HOP + 1
    for first in range(0, frame_count(wav), step):
        last = min(first + step, frame_count(wav)) - 1
        x = wav.mono_slice(first * HOP, last * HOP + N_FFT)
        power = np.abs(np.fft.rfft(np.lib.stride_tricks.sliding_window_view(x, N_FFT)[::HOP] * window, axis=1)) ** 2 + EPS
        mean = power.mean(axis=1)
        flatness = np.exp(np.log(power).mean(axis=1)) / mean
        power -= mean[:, None]
        norm = np.linalg.norm(power, axis=1)
        valid = norm > 1e-9 * mean  # below that the difference from flat is rounding error
        power[~valid] = 0.0
        yield first, (power / np.where(valid, norm, 1.0)[:, None]).astype(np.float32), flatness, valid


def _frame_track(wav: PcmSource) -> tuple[np.ndarray, np.ndarray]:
    """Per frame: whether it is a candidate (valid and not flat), and its coherence with the frame before."""
    candidate, coherence = np.zeros(frame_count(wav), bool), np.zeros(frame_count(wav), np.float32)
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


def audio_activity(wav: PcmSource) -> dict[str, Any]:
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
    if frame_count(query) > MAX_QUERY_FRAMES:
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
    score = np.zeros(max(0, frame_count(target) - int(offsets[-1])), np.float32)
    for first, block, _, _ in _spectra(target):  # invalid target frames are zero rows: they add nothing
        for t, row in enumerate(block @ shape.T, first):
            start = t - offsets
            inside = (start >= 0) & (start < score.size)
            score[start[inside]] += row[inside]
    score /= frames.size
    found = [(p, p + int(offsets[-1]), float(score[p])) for p in _peaks(score, target.rate) if score[p] >= NCC_MIN]
    return _heard("matched" if found else "no_match", found, target.rate)


def speech_window(wav: PcmSource, start: int) -> tuple[int, bool]:
    """`(end, whether it holds structured, changing sound)` of the window that begins at sample `start`."""
    end = min(start + int(STT_WINDOW_S * wav.rate), wav.samples)
    if end < wav.samples:
        whole = Part(wav, start, end - start)
        first = max(0, frame_count(whole) - int(STT_SEEK_S * wav.rate / HOP))
        quiet = np.ones(frame_count(whole), np.int8)
        for a, b in _active(*_frame_track(whole))[0]:
            quiet[a:b] = 0
        edges = np.flatnonzero(np.diff(np.concatenate([[0], quiet[first:], [0]])))
        if edges.size:
            a, b = max(zip(edges[::2], edges[1::2]), key=lambda run: run[1] - run[0])
            end = start + (first + int(a + b) // 2) * HOP + N_FFT // 2
    return end, audio_activity(Part(wav, start, end - start))["activity_status"] == "active"


def _speech_input(wav: PcmSource, start: int, end: int) -> np.ndarray:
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


class Spoken(NamedTuple):
    """How a transcript is kept."""
    modality: str = "audio_transcript"
    locator: str = "audio:t={}-{}"
    about: dict[str, Any] = {}
    spec: str = ""  # instead of `stt_spec`


def read_speech(wav: PcmSource, task: dict[str, Any], result: dict[str, Any], deadline: float, kept: Spoken = Spoken()) -> None:
    """Transcribe from `start_sample` on. A window is released only once both of its neighbours were read too, because half
    of a secret may be in either; next to one that could not be read it is withheld. Silence keeps nothing apart: what was said
    before it still counts as the neighbour. So `context_sample` is where the last window with words before `start_sample`
    begins, or the last one if there were none yet, and None if what was last said there was not read. `gaps` lists the windows without a transcript that may
    hold speech. If `next_sample` is `start_sample`, nothing was achieved."""
    start, before, most = task["start_sample"], task.get("context_sample"), task.get("windows", STT_WINDOWS)
    status, folder = _moonshine.find_model()
    result.update(stt_status=status, stt_spec=kept.spec or stt_spec(), next_sample=start, context_sample=before,
                  complete=start >= wav.samples, gaps=[])
    if folder is None:
        return

    check = wav.video.envelope.check if isinstance(wav, VideoPcm) else lambda: None

    def hear(at: int) -> Heard:
        try:
            end, lively = speech_window(wav, at)
            if isinstance(wav, VideoPcm) and wav.torn(at, end):
                return Heard(at, end, "audio_gap")
        except Refused as exc:
            if exc.reason != "deferred":
                raise
            return Heard(at, at, "deadline")  # there was no time to decode it
        return listen(at, end, lively)

    def listen(at: int, end: int, lively: bool) -> Heard:
        if not lively or end - at < STT_LEAST_S * wav.rate:
            return Heard(at, end, "no_speech")
        try:
            model = _moonshine.load(folder)
            check()
            text = model.transcribe(_speech_input(wav, at, end), deadline)
            check()
            return Heard(at, end, "ok", unicodedata.normalize("NFKC", text))
        except _moonshine.Abstained as exc:
            return Heard(at, end, exc.reason)
        except (OSError, _moonshine.NotPinned):  # its files changed since they were looked for
            result["stt_status"] = "model_invalid"
            return Heard(at, end, "inference_error")
        except Refused:
            raise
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
                kept.modality, kept.locator.format(ms(w.start), ms(w.end)), extractor_spec=result["stt_spec"],
                text_excerpt=text[:MAX_EXCERPT_CHARS],
                metadata={"start_ms": ms(w.start), "end_ms": ms(w.end), "stt_status": "ok", "secret_hits": hits,
                          "excerpt_truncated": len(text) > MAX_EXCERPT_CHARS, **kept.about}))
        elif w.status != "no_speech":
            result["gaps"].append([ms(w.start), ms(w.end), "context_unscanned" if w.status == "ok" else w.status])
        if w.status == "ok":
            clear, spoken, before = True, True, w.start
        elif w.status != "no_speech":
            clear, spoken, before = False, False, None
        elif clear and not spoken:
            before = w.start
        result.update(next_sample=w.end, context_sample=before, complete=last)


def read_video_speech(video: Video, task: dict[str, Any], result: dict[str, Any], deadline: float) -> None:
    """Transcribe the sound of a video. `samples` is how much of it there is, as an earlier answer said."""
    if video.sound is None:
        raise Refused("no_audio_stream")
    pcm = VideoPcm(video, samples=task.get("samples"), deadline=deadline)
    result.update(stt_rate=pcm.rate, stt_samples=pcm.samples)
    read_speech(pcm, task, result, deadline, Spoken("video_transcript", "video:t={}..{}", {
        "audio_stream": video.sound.index, "transcript_verified": False}, video_stt_spec(video.sound.index, video.origin_us)))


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
READERS = dict(zip(TASKS, (read_pdf, read_image, read_audio)))  # a video is never held whole: `read_video` opens it itself


def _check_video_task(task: dict[str, Any]) -> None:
    count = lambda name, low=0: task.get(name) is None or type(task[name]) is int and task[name] >= low
    start, size, folder, context = task.get("task_start_ms"), task.get("slice_ms", VIDEO_SLICE_MS), task.get("shard_dir"), task.get("context", [])
    if not count("task_start_ms") or (start or 0) % 1000 or type(size) is not int or size % 1000 or not 1000 <= size <= MAX_SLICE_MS:
        raise ValueError(f"task_start_ms and slice_ms must be whole seconds, and slice_ms at most {MAX_SLICE_MS}")
    if not count("samples", 1) or start is not None and task.get("start_sample") is not None:
        raise ValueError("samples must be a number of samples, and task_start_ms and start_sample are for separate requests")
    if folder is not None and not (isinstance(folder, str) and Path(folder).is_absolute() and Path(folder).name == temporal.FOLDER
                                   and _moonshine._safe_local_path(folder) is not None):
        raise ValueError(f"shard_dir must be an absolute path on this computer that ends in {temporal.FOLDER}")
    part = lambda p, most: isinstance(p, list) and len(p) == 2 and all(type(at) is int for at in p) and 0 <= p[0] < p[1] <= min(MAX_VIDEO_MS, p[0] + most)
    sheet, refine, known, keyframe = task.get("sheet"), task.get("refine"), task.get("known_tiles") or {}, task.get("keyframe")
    if sum(task.get(name) is not None for name in ("task_start_ms", "start_sample", "sheet", "keyframe", "refine")) > 1:
        raise ValueError("task_start_ms, start_sample, sheet, keyframe and refine are for separate requests")
    if keyframe is not None and not (isinstance(keyframe, list) and len(keyframe) == 2 and type(keyframe[0]) is int
                                     and 0 <= keyframe[0] <= MAX_VIDEO_MS and _hex(keyframe[1])):
        raise ValueError("keyframe must be [ms, digest of its picture]")
    if sheet is not None and not part(sheet, MAX_VIDEO_RENDER_MS) or not (isinstance(known, dict) and len(known) <= MAX_KNOWN_TILES and all(
            _hex(k) and isinstance(v, str) and len(v) <= MAX_TILE_TEXT for k, v in known.items())):
        raise ValueError(f"sheet must be [start_ms, end_ms] of at most {MAX_VIDEO_RENDER_MS} ms, and known_tiles the text of clean tiles by digest")
    if refine is not None and not (isinstance(refine, list) and 0 < len(refine) <= MAX_REFINED and all(part(p, MAX_REFINED_MS) for p in refine)
                                   and sum(b - a for a, b in refine) <= MAX_REFINED_MS):
        raise ValueError(f"refine must list at most {MAX_REFINED} parts of {MAX_REFINED_MS} ms together")
    region, until = task.get("region"), task.get("refine_until_ms")
    if (region, until) != (None, None) and refine is None or not count("refine_until_ms") or region is not None and not (
            isinstance(region, list) and len(region) == 4 and all(type(at) is int for at in region)
            and 0 <= region[0] < region[1] <= temporal.GRID[0] and 0 <= region[2] < region[3] <= temporal.GRID[1]):
        raise ValueError("region must be [first row, end, first column, end] of the grid, and refine_until_ms a time, both only with refine")
    root, index = task.get("corpus_root"), task.get("index_dir")
    if any(at is not None and not (isinstance(at, str) and Path(at).is_absolute()) for at in (root, index)) or (
            root is not None and Path(root, task["source_id"]) != Path(task["path"])) or (
            None not in (index, folder) and Path(index, temporal.FOLDER) != Path(folder)):
        raise ValueError("corpus_root and index_dir must be absolute, the path that of the source in corpus_root, and shard_dir in index_dir")
    if not (isinstance(context, list) and len(context) <= MAX_UNITS and (folder or not context) and all(
            isinstance(s, dict) and all(type(s.get(k)) is int for k in ("start_ms", "end_ms", "rows")) and isinstance(s.get("sha256"), str)
            for s in context)):
        raise ValueError("context must list shards in shard_dir")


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
            if kind == "videos":
                _check_video_task(task)
            if kind in ("audio_wavs", "videos"):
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
            queued = len(ocr.waiting)
            try:
                if time.monotonic() >= ocr.deadline:
                    raise Refused("deferred")
                if kind == "videos":
                    read_video(task, result, ocr)
                else:
                    READERS[kind](read_source(task), task, result, ocr)
            except Exception as exc:  # noqa: BLE001 - one bad file must not cost the others
                del ocr.waiting[queued:]
                missing = isinstance(exc, (ImportError, extract.ExtractorUnavailableError))
                reason = getattr(exc, "reason", "failed")
                # Only the type: a library's message may quote the file.
                result.update(status="unavailable" if missing else reason, error=type(exc).__name__, observations=[])
                for name in ("refined", "sheet", "keyframe"):
                    result.pop(name, None)
                if reason in ("stale_source", "unreadable"):  # what was seen was not in this file; else a secret is told of all the same
                    result = {k: result[k] for k in ("source_id", "occurrence_id", "raw_sha256", "task", "status", "error", "observations")}
                    results[-1] = result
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
