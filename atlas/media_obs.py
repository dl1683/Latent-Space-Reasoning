"""Which media files are current, and what was derived from them: two sidecars bound to one snapshot generation.

The text index holds neither binary media nor PDF pages without text. `MediaCensus` lists those sources and gives each
an opaque pointer. `MediaObservationStore` keeps what was derived from them (recognized text and speech, notes and links,
sound activity) as untrusted data, never as source text. An observation counts only while the census still lists the exact
file it was made from. Neither class locks: the owner serializes writes and publishes copies.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import re
import time
from importlib import metadata
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, NamedTuple, Sequence

from .extract import canonical_json
from .traces import _MEDIA_PTR, MAX_SIDECAR_BYTES, Generation, MediaRef, _count, _hex, _require, _Sidecar

MEDIA_SUFFIXES = {**dict.fromkeys(("png", "jpg", "jpeg", "webp"), "image"), "wav": "audio",
                  **dict.fromkeys(("mp4", "mkv", "webm"), "video"), "pdf": "pdf"}
OCR_PACKAGES = ("rapidocr", "rapidocr-onnxruntime")  # the current name of the package first, then its earlier one
MEDIA_POLICY_VERSION = "media_obs.v3"
MIN_LINE_SCORE = 0.5  # a line recognized with less confidence counts as not read


def ocr_backend() -> tuple[str, str] | None:
    """`(package, version)` of the text recognition that is installed and used, without importing it."""
    for name in OCR_PACKAGES:
        try:
            return name, metadata.version(name)
        except metadata.PackageNotFoundError:
            pass
    return None


def inspection_policy(backend: tuple[str, str] | None) -> dict[str, Any]:
    """Everything a stored verdict depends on. A store saved under another policy keeps only its `secret` verdicts."""
    return {"schema_ver": MEDIA_POLICY_VERSION, "max_dpi": 150, "max_edge": 2048, "max_pixels": 3000000,
            "max_input_pixels": 16000000, "max_png_bytes": 737280, "max_wav_bytes": 67108864,
            "audio_params": {"n_fft": 512, "hop": 256, "wiener_max": 0.74, "ncc_min": 0.26, "flux_min": 0.02,
                             "peak_ratio": 0.85}, "secret_policy_ver": "v2b.2", "pixel_coverage": "full_page",
            "min_line_score": MIN_LINE_SCORE, "ocr_backend": list(backend) if backend else None}


POLICY = inspection_policy(ocr_backend())
POLICY_DIGEST = hashlib.sha256(canonical_json(POLICY)).hexdigest()
TRUST_TIER = "derived_untrusted"
HEAD_BYTES = 8192  # room kept in the census file for everything but its rows
MAX_EXCERPT_CHARS, MAX_ITEMS, MAX_RECORD_BYTES, MAX_RESULTS, MAX_QUERY_TERMS = 2000, 64, 64 * 1024, 50, 32
# How far recordings were transcribed is never shed, or they would be transcribed again and again. So room is set aside for each
# at its largest, and one that comes when there is none left is not begun. Its first gaps are kept, the others only counted.
MAX_STT_PROGRESS, MAX_STT_PROGRESS_BYTES, STT_ENTRY_BYTES, MAX_STT_GAPS = 4096, MAX_SIDECAR_BYTES * 3 // 4, 800, 8
_SHED_FIRST = {"video_keyframe": 0, "pdf_page_ocr": 0, "audio_activity": 2, "pdf_annot_link": 2}  # any other: 1
_TIMED = re.compile(r"audio:t=(?:0|[1-9][0-9]*)-[1-9][0-9]*")
_NAME, _POINTER = re.compile(r"[a-z][a-z0-9_]{0,31}"), re.compile(r"mptr:[0-9a-f]{32}")
_DERIVED = ("modality", "locator", "text_excerpt", "semantic_objects", "acoustic_occurrences", "render_png_sha256")
_IDENTITY = ("source_id", "occurrence_id", "raw_sha256", "modality", "locator", "extractor_spec", "derived_digest")


def _with_gaps(state: Mapping[str, Any], more: Iterable[Sequence[Any]]) -> dict[str, Any]:
    """`state` with `more` gaps. Those that follow one another for the same reason become one."""
    gaps: list[list[Any]] = []
    for start, end, reason in sorted([*state["gaps"], *map(list, more)]):
        if gaps and gaps[-1][1:] == [start, reason]:
            gaps[-1][1] = end
        else:
            gaps.append([start, end, reason])
    omitted = state.get("gaps_omitted", 0) + max(0, len(gaps) - MAX_STT_GAPS)
    return {**state, "gaps": gaps[:MAX_STT_GAPS], **({"gaps_omitted": omitted} if omitted else {})}


def _digest(value: Any) -> str:
    return hashlib.sha256(canonical_json(value)).hexdigest()


def media_modality(source_id: str) -> str | None:
    """`image`, `audio`, `video` or `pdf` for a file the census can list, else None."""
    return MEDIA_SUFFIXES.get(source_id.rsplit("/", 1)[-1].lower().rpartition(".")[2])


class MediaSource(NamedTuple):
    source_id: str
    occurrence_id: int
    raw_sha256: str
    byte_len: int
    modality: str

    @property
    def pointer(self) -> str:
        """Opaque id of exactly these bytes in this life of the file."""
        return "mptr:" + _digest(self[:3])[:32]


class MediaCensus(_Sidecar):
    """The current media sources. An edit keeps a source's `occurrence_id`; one that was gone and comes back gets a new
    one, even with the same bytes. Ids start from the clock, so a lost file never leads to an id being used again."""
    FILENAME, SCHEMA = "media_census.v1.json", "atlas.media_census.v1"
    _SAVED = ("media_rev", "next_occurrence_id", "omitted")

    def __init__(self, generation: Generation):
        super().__init__(generation)
        self.media_rev, self.next_occurrence_id, self.omitted = 0, time.time_ns() // 1000, 0
        self.sources: dict[str, MediaSource] = {}
        self._by_pointer: dict[str, MediaSource] = {}

    def update(self, generation: Generation, observed: Mapping[str, tuple[str, int]], *,
               unread: Iterable[str] = ()) -> dict[str, list[str]]:
        """Replace the census by one scan of the folder and return the ids it `added`, `modified` and `removed`.

        `observed` maps each admitted media file to `(raw_sha256, byte_len)`. A file in `unread` exists but could not be
        read, and keeps its entry. `media_rev` rises when anything changed. A new lineage or an older generation gives
        every source a new occurrence. Files that do not fit in the sidecar are counted in `omitted`; listed ones stay."""
        from .snapshot import is_withheld_path

        generation.cursor  # raises before anything changes
        for sid, (sha, size) in observed.items():
            _require(media_modality(sid) and _hex(sha) and _count(size), "invalid_media_source")
        reset = generation.lineage != self.generation.lineage or generation[1:3] < self.generation[1:3]
        old, now = self.sources, {}
        room, self.omitted, next_id = MAX_SIDECAR_BYTES - HEAD_BYTES, 0, self.next_occurrence_id
        for sid in sorted(observed.keys() | (old.keys() & set(unread)), key=lambda s: (s not in old, s)):
            if is_withheld_path(sid):
                continue
            known, (sha, size) = old.get(sid), observed.get(sid) or old[sid][2:4]
            fresh = reset or known is None
            entry = MediaSource(sid, next_id if fresh else known.occurrence_id, sha, size, media_modality(sid))
            room -= len(canonical_json(entry)) + 1
            if room < 0:
                self.omitted += 1
                continue
            now[sid], next_id = entry, next_id + fresh
        delta = {"added": sorted(now.keys() - old.keys()), "removed": sorted(old.keys() - now.keys()),
                 "modified": sorted(s for s in now.keys() & old.keys() if now[s] != old[s])}
        self.generation, self.sources, self.next_occurrence_id = generation, now, next_id
        self.media_rev += any(delta.values())
        self._by_pointer = {s.pointer: s for s in now.values()}
        return delta

    def is_active(self, source_id: str, occurrence_id: int, raw_sha256: str) -> bool:
        entry = self.sources.get(source_id)
        return entry is not None and entry[:3] == (source_id, occurrence_id, raw_sha256)

    def resolve(self, pointer: str) -> MediaSource:
        """The current source behind a media pointer. TraceError `stale_media_pointer` once its bytes are not current."""
        _require(isinstance(pointer, str) and _POINTER.fullmatch(pointer), "invalid_pointer")
        _require(pointer in self._by_pointer, "stale_media_pointer")
        return self._by_pointer[pointer]

    def _doc(self) -> dict[str, Any]:
        return {**super()._doc(), "sources": [list(self.sources[s]) for s in sorted(self.sources)]}

    def _restore(self, doc: Mapping[str, Any]) -> None:
        from .snapshot import is_withheld_path

        rows = [MediaSource(*row) for row in doc["sources"]]
        _require(all(_count(doc[name]) for name in self._SAVED) and all(
            _count(r.occurrence_id) and r.occurrence_id < doc["next_occurrence_id"] and _hex(r.raw_sha256)
            and _count(r.byte_len) and r.modality == media_modality(r.source_id) and not is_withheld_path(r.source_id)
            for r in rows), "damaged")
        super()._restore(doc)
        self.sources = {r.source_id: r for r in rows}
        self._by_pointer = {r.pointer: r for r in rows}

    def _shed(self) -> None:
        """Nothing to do: `update` lists only what fits."""


def _clean(value: Any, key: str = "") -> tuple[Any, int]:
    """`value` with every secret in its strings blanked, and how many there were. Digests are not secrets."""
    from .visual_open import redact_visual_text

    if isinstance(value, str) and not (key.endswith(("digest", "sha256")) and _hex(value)):
        return redact_visual_text(value)
    if isinstance(value, Mapping):
        pairs = {k: _clean(v, k) for k, v in value.items()}
        return {k: v for k, (v, _) in pairs.items()}, sum(n for _, n in pairs.values())
    if isinstance(value, (list, tuple)):
        items = [_clean(v, key) for v in value]
        return [v for v, _ in items], sum(n for _, n in items)
    return value, 0


def _strings(value: Any) -> Iterable[str]:
    if isinstance(value, str):
        yield value
    elif isinstance(value, (dict, list)):
        for item in value.values() if isinstance(value, dict) else value:
            yield from _strings(item)


class MediaObservationStore(_Sidecar):
    """Derived, untrusted observations, one per source, modality, locator and extractor.

    `page_sig_hints` keeps the last known signature of each PDF page. It only decides which pages of a changed PDF are
    read again first: `page_progress`, which is bound to the exact file, decides which still have to be. `pixel_verdicts`
    says what was found in the pixels of the exact file, and outlives the observations that said so. `transcript_progress`
    says how far an audio file was transcribed, and by what: another `stt_spec` begins again, and changes nothing else."""
    FILENAME, SCHEMA = "media_obs.v1.json", "atlas.media_obs.v1"
    _SAVED = ("observations", "page_sig_hints", "page_progress", "pixel_verdicts", "next_seq",
              "shed_records", "transcript_progress")

    def __init__(self, generation: Generation, *, policy_digest: str = POLICY_DIGEST):
        super().__init__(generation)
        self.policy_digest, self.next_seq, self.shed_records = policy_digest, 0, 0
        self.observations: dict[str, dict[str, Any]] = {}  # obs_id -> record
        self.page_sig_hints: dict[str, dict[str, str]] = {}  # source_id -> {page: signature}
        self.page_progress: dict[str, list[Any]] = {}  # source_id -> [occurrence_id, raw_sha256, pages done]
        self.pixel_verdicts: dict[str, list[Any]] = {}  # source_id -> [occurrence_id or None, raw_sha256, {locator: verdict}]
        # source_id -> [occurrence_id, raw_sha256, {stt_spec, rate, samples, next_sample, context_sample, gaps, gaps_omitted?}]
        self.transcript_progress: dict[str, list[Any]] = {}
        self.source_index: dict[str, set[str]] = {}  # source_id -> obs_ids; rebuilt on load, never saved

    @classmethod
    def load(cls, index_dir: str | Path, generation: Generation, **options: Any) -> "MediaObservationStore":
        """As for every sidecar, but an intact file saved under another generation or policy keeps its `secret` verdicts.

        Those verdicts are keyed by source and raw hash until a census binds them to the current occurrence. All else is
        dropped, every page is read again, and `load_status` still reports the mismatch."""
        store = super().load(index_dir, generation, **options)
        if store.load_status in ("generation_mismatch", "policy_mismatch"):
            try:
                with open(Path(index_dir) / cls.FILENAME, "rb") as fh:
                    payload = json.loads(fh.read(MAX_SIDECAR_BYTES + 1))["payload"]
                # Loading under its saved identities applies every integrity check before any verdict is trusted.
                old = super().load(index_dir, Generation(*payload["generation"]),
                                   **{**options, "policy_digest": payload["policy_digest"]})
            except (OSError, ValueError, LookupError, TypeError, AttributeError, RecursionError):
                return store
            if old.load_status == "ok":
                store.pixel_verdicts = {sid: [None, *entry[1:]] for sid, entry in old._secret_verdicts().items()}
        return store

    def _secret_verdicts(self) -> dict[str, list[Any]]:
        return {sid: [*entry[:2], held] for sid, entry in self.pixel_verdicts.items()
                if (held := {place: v for place, v in entry[2].items() if v == "secret"})}

    def _check(self, census: MediaCensus, source: MediaSource | None = None) -> None:
        _require(census.generation == self.generation, "generation_mismatch")
        _require(source is None or census.is_active(*source[:3]), "stale_media_source")

    def _drop(self, obs_ids: Iterable[str]) -> None:
        for obs_id in obs_ids:
            sid = self.observations.pop(obs_id)["source_id"]
            self.source_index[sid].discard(obs_id)
            if not self.source_index[sid]:
                del self.source_index[sid]

    def add(self, census: MediaCensus, source: MediaSource, *, modality: str, locator: str, extractor_spec: str,
            text_excerpt: str = "", semantic_objects: Sequence[Mapping[str, Any]] = (),
            acoustic_occurrences: Sequence[Mapping[str, Any]] = (), render_png_sha256: str | None = None,
            metadata: Mapping[str, Any] | None = None) -> str:
        """Keep one observation of a current source and return its `obs_id`; it replaces an earlier one of the same place.

        Text is redacted whole and cut afterwards. To let `pixel_inspection` vouch for a picture, an extractor that read
        all of it, not only a part, passes `pixels_inspected=True`, `full_page_inspected=True` and, as `secret_hits`,
        how many secrets it blanked itself."""
        self._check(census, source)
        _require(all(isinstance(v, str) for v in (modality, locator, extractor_spec, text_excerpt))
                 and _NAME.fullmatch(modality) and 0 < len(locator) <= 200 and 0 < len(extractor_spec) <= 200
                 and (render_png_sha256 is None or _hex(render_png_sha256))
                 and (modality != "audio_transcript" or _TIMED.fullmatch(locator)), "invalid_observation")
        meta = dict(metadata or {})
        text, hits = _clean(text_excerpt)
        objects, more = _clean(list(semantic_objects))
        sounds = copy.deepcopy(list(acoustic_occurrences))
        meta, again = _clean(meta)
        if "secret_hits" in meta or hits + more + again:
            given = meta.get("secret_hits", 0)
            _require(_count(given), "invalid_observation")
            meta["secret_hits"] = given + hits + more + again
        for name, items in (("semantic_objects", objects), ("acoustic_occurrences", sounds)):
            if len(items) > MAX_ITEMS:
                meta[name + "_omitted"] = len(items) - MAX_ITEMS
        if len(text) > MAX_EXCERPT_CHARS:
            meta["excerpt_truncated"] = True
        if modality == "audio_activity":  # sound was located, never transcribed
            meta |= {"transcript_text": None, "abstention": "acoustic_activity_only",
                     "ambiguous_occurrences": len(sounds) > 1}
        record = {**dict(zip(_IDENTITY, source[:3])), "modality": modality, "locator": locator,
                  "extractor_spec": extractor_spec, "text_excerpt": text[:MAX_EXCERPT_CHARS],
                  "semantic_objects": objects[:MAX_ITEMS], "acoustic_occurrences": sounds[:MAX_ITEMS],
                  "render_png_sha256": render_png_sha256, "trust_tier": TRUST_TIER, "metadata": meta, "seq": self.next_seq}
        try:
            encoded = canonical_json(record)
        except (TypeError, ValueError):
            _require(False, "invalid_observation")
        _require(len(encoded) <= MAX_RECORD_BYTES, "observation_too_large")
        record = json.loads(encoded)  # exactly what a reload will hold
        record["derived_digest"] = _digest({name: record[name] for name in _DERIVED})
        record["obs_id"] = _digest([record[name] for name in _IDENTITY])[:24]
        place = [record[name] for name in _IDENTITY[3:6]]
        self._drop([i for i in self.source_index.get(source.source_id, ())
                    if [self.observations[i][name] for name in _IDENTITY[3:6]] == place])
        self.observations[record["obs_id"]] = record
        self.source_index.setdefault(source.source_id, set()).add(record["obs_id"])
        hits = meta.get("secret_hits")
        whole = meta.get("pixels_inspected") is True and meta.get("full_page_inspected") is True
        if source.modality != "audio" and (hits or hits == 0 and whole):  # a sound has no pixels
            verdicts = self.pixel_verdicts.get(source.source_id)
            if verdicts is None or verdicts[1] != source.raw_sha256 or verdicts[0] not in (None, source.occurrence_id):
                verdicts = self.pixel_verdicts[source.source_id] = [*source[1:3], {}]
            elif verdicts[0] is None:
                verdicts[0] = source.occurrence_id  # bind secrets preserved by a cold load to this occurrence
            if verdicts[2].get(locator) != "secret":  # a later reading that misses it does not remove it
                verdicts[2][locator] = "secret" if hits else "clean"
        self.next_seq += 1
        return record["obs_id"]

    def on_corpus_delta(self, generation: Generation, census: MediaCensus, *,
                        preserved: Iterable[str] = ()) -> list[str]:
        """Rebind to `generation` and its census, and return the ids of the observations that went. Every one whose file
        changed in any byte, was withdrawn or came back goes at once, also for pages that look the same."""
        generation.cursor  # raises before anything changes
        _require(census.generation == generation, "generation_mismatch")
        gone = sorted(i for i, r in self.observations.items() if not census.is_active(*(r[n] for n in _IDENTITY[:3])))
        self._drop(gone)
        self.page_progress = {s: p for s, p in self.page_progress.items() if census.is_active(s, *p[:2])}
        self.transcript_progress = {s: p for s, p in self.transcript_progress.items() if census.is_active(s, *p[:2])}
        verdicts, preserved = {}, set(preserved)
        for sid, entry in self.pixel_verdicts.items():
            current = census.sources.get(sid)
            if census.is_active(sid, *entry[:2]):
                verdicts[sid] = entry
            elif entry[0] is None and sid in preserved:
                verdicts[sid] = entry  # a transient scan failure cannot disprove these bytes
            elif entry[0] is None and current is not None and current.raw_sha256 == entry[1]:
                verdicts[sid] = [current.occurrence_id, *entry[1:]]
        self.pixel_verdicts = verdicts
        self.page_sig_hints = {s: h for s, h in self.page_sig_hints.items() if s in census.sources}
        self.generation = generation
        return gone

    def pages_to_extract(self, census: MediaCensus, source: MediaSource, live_sigs: Sequence[str]) -> list[int]:
        """The pages of a PDF not yet read from exactly these bytes: first those whose signature is `unknown` or differs
        from the last known one, then all others. `live_sigs` has one signature for every page."""
        self._check(census, source)
        progress, known = self.page_progress.get(source.source_id), self.page_sig_hints.get(source.source_id, {})
        done = set(progress[2]) if progress and tuple(progress[:2]) == source[1:3] else ()
        same = lambda p: live_sigs[p] != "unknown" and known.get(str(p)) == live_sigs[p][:16]
        return sorted((p for p in range(len(live_sigs)) if p not in done), key=lambda p: (same(p), p))

    def mark_page_extracted(self, census: MediaCensus, source: MediaSource, page: int, sig: str) -> None:
        """Note that `page` was read from the current bytes, whether or not anything was found on it."""
        self._check(census, source)
        _require(_count(page) and isinstance(sig, str), "invalid_page")
        progress = self.page_progress.get(source.source_id)
        done = progress[2] if progress and tuple(progress[:2]) == source[1:3] else []
        self.page_progress[source.source_id] = [*source[1:3], sorted({*done, page})]
        self.page_sig_hints.setdefault(source.source_id, {})[str(page)] = sig[:16]

    def transcript_state(self, source: MediaSource) -> dict[str, Any] | None:
        """How far exactly these bytes were transcribed; None until their sound was located. Not to be changed."""
        entry = self.transcript_progress.get(source.source_id)
        return entry[2] if entry and tuple(entry[:2]) == source[1:3] else None

    def stt_overflow(self, source: MediaSource) -> bool:
        """Whether the retained cursors leave no room for this recording, independently of shed page markers."""
        return source.source_id not in self.transcript_progress and self.stt_progress_capped

    @property
    def stt_progress_capped(self) -> bool:
        """Whether there is no room to follow another recording. Those already followed go on."""
        return len(self.transcript_progress) >= MAX_STT_PROGRESS or sum(
            len(json.dumps(sid)) + STT_ENTRY_BYTES for sid in self.transcript_progress) >= MAX_STT_PROGRESS_BYTES

    def begin_transcript(self, census: MediaCensus, source: MediaSource, stt_spec: str, *, rate: int, samples: int) -> None:
        """Note that a current recording of `samples` samples may be transcribed, from its beginning. One that was begun already
        goes on where it is, and a new one is not begun while `stt_progress_capped`."""
        self._check(census, source)
        _require(isinstance(stt_spec, str) and _count(rate) and rate and _count(samples), "invalid_progress")
        now = self.transcript_state(source)
        if now and (now["stt_spec"], now["rate"], now["samples"]) == (stt_spec, rate, samples) or (
                source.source_id not in self.transcript_progress and self.stt_progress_capped):
            return
        self.transcript_progress[source.source_id] = [*source[1:3], {
            "stt_spec": stt_spec, "rate": rate, "samples": samples, "next_sample": 0, "context_sample": None, "gaps": []}]

    def advance_transcript(self, census: MediaCensus, source: MediaSource, stt_spec: str, *, next_sample: int,
                           context_sample: int | None, gaps: Sequence[Sequence[Any]] = ()) -> None:
        """Note that everything before `next_sample` is done; `gaps` are the `[start_ms, end_ms, reason]` that have no
        transcript. It only ever moves on, so that no part is transcribed twice."""
        self._check(census, source)
        now = self.transcript_state(source)
        _require(now and now["stt_spec"] == stt_spec and _count(next_sample) and now["next_sample"] < next_sample <= now["samples"]
                 and (context_sample is None or _count(context_sample) and context_sample < next_sample)
                 and all(len(g) == 3 and _count(g[0]) and _count(g[1]) and _NAME.fullmatch(g[2]) for g in gaps), "invalid_progress")
        self.transcript_progress[source.source_id] = [*source[1:3], {
            **_with_gaps(now, gaps), "next_sample": next_sample, "context_sample": context_sample}]

    def retire_transcripts(self, stt_spec: str) -> None:
        """Forget every transcript that was not made by `stt_spec`, so that those recordings are transcribed again."""
        self._drop([i for i, r in self.observations.items()
                    if r["modality"] == "audio_transcript" and r["extractor_spec"] != stt_spec])
        self.transcript_progress = {
            sid: entry if entry[2]["stt_spec"] == stt_spec else
            [*entry[:2], {"stt_spec": stt_spec, "rate": entry[2]["rate"], "samples": entry[2]["samples"], "next_sample": 0,
                          "context_sample": None, "gaps": []}]
            for sid, entry in self.transcript_progress.items()}

    def has_complete_semantic_observations(self, source_id: str, occurrence_id: int, raw_sha256: str,
                                           locator: str) -> bool:
        """Whether this exact page was read completely enough to verify even an empty semantic result.

        Page progress proves a legitimately empty page. Any retained semantic record must also be untruncated. Evicting
        that record removes the page's progress, so an eviction cannot leave an empty result looking verified."""
        progress = self.page_progress.get(source_id)
        prefix = "pdf:page="
        if (not progress or tuple(progress[:2]) != (occurrence_id, raw_sha256) or not locator.startswith(prefix)
                or not locator[len(prefix):].isdigit() or int(locator[len(prefix):]) not in progress[2]):
            return False
        for obs_id in self.source_index.get(source_id, ()):
            record = self.observations[obs_id]
            if (record["modality"] == "pdf_annot_link" and record["locator"] == locator
                    and tuple(record[name] for name in _IDENTITY[:3]) == (source_id, occurrence_id, raw_sha256)):
                about = record["metadata"]
                if about.get("truncated") or about.get("semantic_objects_omitted"):
                    return False
        return True

    def get(self, obs_id: str, active_census: MediaCensus) -> dict[str, Any]:
        """A copy of one observation, if the file it was made from is still current."""
        self._check(active_census)
        record = self.observations.get(obs_id)
        _require(record and active_census.is_active(*(record[n] for n in _IDENTITY[:3])), "stale_observation")
        return copy.deepcopy(record)

    def pixel_inspection(self, active_census: MediaCensus, source_id: str, locator: str | None = None) -> str | None:
        """`clean` if text recognition read all of a current image, or of the PDF page `locator`, and found no secret;
        `secret` if any observation of that place ever held one; None if it was not read, or only in part. A whole PDF
        is never `clean`: name a page. Only `clean` lets a caller tell the renderer `full_page_inspected=True`."""
        self._check(active_census)
        verdicts = self.pixel_verdicts.get(source_id)
        if verdicts is None:
            return None
        current = active_census.sources.get(source_id)
        exact = active_census.is_active(source_id, *verdicts[:2])
        preserved = verdicts[0] is None and current is not None and current.raw_sha256 == verdicts[1]
        if not (exact or preserved):
            return None
        found = [v for place, v in verdicts[2].items() if locator in (None, place)]
        if "secret" in found:
            return "secret"
        return "clean" if exact and found and (locator is not None or media_modality(source_id) != "pdf") else None

    def search(self, query: str, active_census: MediaCensus, k: int = 8,
               admits: Callable[[MediaSource], bool] = lambda source: True) -> list[dict[str, Any]]:
        """The best `k` observations by weighted word match, oldest first among equals, each with its `score` and
        the `media_ptr` of its source.
        Only observations of files that `active_census` still lists, and that `admits` lets through, are considered. A window
        of a recording is found by what was said in it; the name of the file finds the recording as a whole."""
        from .chunk import tokenize_generic

        self._check(active_census)
        terms = list(dict.fromkeys(tokenize_generic(query)))[:MAX_QUERY_TERMS]
        texts = {i: "\n".join(("" if r["modality"] == "audio_transcript" else r["source_id"], r["text_excerpt"],
                               *_strings(r["semantic_objects"]))).lower()
                 for i, r in self.observations.items() if active_census.is_active(*(r[n] for n in _IDENTITY[:3]))
                 and admits(active_census.sources[r["source_id"]])}
        scores: dict[str, float] = {}
        for term in terms:
            word = re.compile(rf"(?<![a-z0-9_]){re.escape(term)}(?![a-z0-9_])")
            counts = {i: n for i, text in texts.items() if term in text and (n := len(word.findall(text)))}
            weight = math.log(1.0 + (len(texts) - len(counts) + 0.5) / (len(counts) + 0.5))
            for i, n in counts.items():
                scores[i] = scores.get(i, 0.0) + weight * n / (n + 1.5)
        best = sorted(scores, key=lambda i: (-scores[i], self.observations[i]["seq"]))[:max(1, min(MAX_RESULTS, k))]
        return [{**copy.deepcopy(self.observations[i]), "score": round(scores[i], 6),
                 "media_ptr": active_census.sources[self.observations[i]["source_id"]].pointer} for i in best]

    def _doc(self) -> dict[str, Any]:
        """Without `transcript_progress` when that is empty, as in every file saved before it existed: such a file must still
        check out byte for byte, or the secrets it knows of would be lost."""
        return {name: value for name, value in super()._doc().items() if value or name != "transcript_progress"}

    def _restore(self, doc: Mapping[str, Any]) -> None:
        from .snapshot import is_withheld_path

        doc = {"transcript_progress": {}, **doc}
        for occurrence_id, sha, at in doc["transcript_progress"].values():
            _require(_count(occurrence_id) and _hex(sha) and isinstance(at["stt_spec"], str) and isinstance(at["gaps"], list)
                     and all(_count(at[n]) for n in ("rate", "samples", "next_sample")) and at["rate"] > 0
                     and _count(at.get("gaps_omitted", 0))
                     and (at["context_sample"] is None or _count(at["context_sample"])), "damaged")
        for obs_id, r in doc["observations"].items():
            _require(r["obs_id"] == obs_id == _digest([r[n] for n in _IDENTITY])[:24] and r["trust_tier"] == TRUST_TIER
                     and r["derived_digest"] == _digest({n: r[n] for n in _DERIVED}) and _count(r["seq"])
                     and isinstance(r["metadata"], dict) and not is_withheld_path(r["source_id"]), "damaged")
        for occurrence_id, sha, places in doc["pixel_verdicts"].values():
            _require((occurrence_id is None or _count(occurrence_id)) and _hex(sha)
                     and set(places.values()) <= ({"secret"} if occurrence_id is None else {"clean", "secret"}), "damaged")
        super()._restore(doc)
        self.source_index = {}
        for obs_id, r in self.observations.items():
            self.source_index.setdefault(r["source_id"], set()).add(obs_id)

    def _shed(self) -> None:
        """Drop an eighth of the least valuable kind: page hints, then recognized page and frame text, oldest first, then
        other observations; then notes, links and sound activity. A dropped record is counted, not read again; that of a
        transcript is also noted as a gap. Last go the progress of pages and the `clean` verdicts, together, so that those
        pages are read again. A `secret` verdict never goes, nor how far a recording was transcribed."""
        if self.page_sig_hints:
            for sid in sorted(self.page_sig_hints)[:-(-len(self.page_sig_hints) // 8)]:
                del self.page_sig_hints[sid]
        elif self.observations:
            rank = {i: _SHED_FIRST.get(r["modality"], 1) for i, r in self.observations.items()}
            lowest = min(rank.values())
            oldest = sorted((i for i in rank if rank[i] == lowest), key=lambda i: (self.observations[i]["seq"], i))
            count = -(-len(oldest) // 8)
            doomed = oldest[:count]
            for obs_id in doomed:
                record = self.observations[obs_id]
                progress = self.page_progress.get(record["source_id"])
                if (record["modality"] == "pdf_annot_link" and progress
                        and tuple(progress[:2]) == (record["occurrence_id"], record["raw_sha256"])):
                    left = [p for p in progress[2] if f"pdf:page={p}" != record["locator"]]
                    if left:
                        progress[2] = left
                    else:
                        del self.page_progress[record["source_id"]]
                if record["modality"] == "audio_transcript" and (entry := self.transcript_progress.get(record["source_id"])):
                    span = [*map(int, record["locator"].partition("=")[2].split("-")), "not_kept"]
                    self.transcript_progress[record["source_id"]] = [*entry[:2], _with_gaps(entry[2], [span])]
            self._drop(doomed)
            self.shed_records += count
        else:
            self.page_progress = {}
            self.pixel_verdicts = self._secret_verdicts()


# ---------------------------------------------------------------------- endpoints of recorded findings
def media_pointer(key: Sequence[Any]) -> str:
    """The pointer of the place in media that `key`, a `MediaRef` or what was kept of one, names."""
    return MediaSource(*key[:3], 0, "").pointer + (f"#{key[3]}" if key[3] else "")


def current_specs() -> tuple[str, str]:
    """What media are read by now, and what transcribes speech."""
    from .media_worker import extractor_spec, stt_spec

    return extractor_spec(), stt_spec()


def resolve_endpoint(census: MediaCensus | None, store: MediaObservationStore | None, pointer: str,
                     specs: tuple[str, str] | None = None) -> tuple[MediaRef, bool]:
    """What a media pointer names now, and whether anything was read there. It reads no file and changes nothing. TraceError
    `stale_media_pointer` once those bytes are not current, `secret_refused` where a secret was found, else `invalid_pointer`: also
    for a PDF without a page, and for a place in a file of which there is no current observation, made by `specs` and with success."""
    from ._open_guard import is_secret_path
    from .snapshot import is_withheld_path

    match, specs = _MEDIA_PTR.fullmatch(pointer), specs or current_specs()
    _require(match and census is not None and store is not None, "invalid_pointer", "media")
    source, locator = census.resolve(match[1]), match[2] or ""
    (sid, *_), (kind, _, at) = source, locator.partition(":")
    _require(census.is_active(*source[:3]), "stale_media_pointer")
    _require(kind in ("", source.modality) and (kind != "audio" or int.__lt__(*map(int, at[2:].split("-")))), "invalid_pointer", "place")
    _require(kind or source.modality != "pdf", "invalid_pointer", "page")
    known = [r for r in map(store.observations.__getitem__, store.source_index.get(sid, ()))
             if tuple(r[n] for n in _IDENTITY[:3]) == source[:3] and r["modality"].partition("_")[0] == source.modality
             and locator in ("", r["locator"])]
    found = [r for r in known if r["extractor_spec"] == specs[r["modality"] == "audio_transcript"] and (
        (status := r["metadata"].get("ocr_status", "ok")) == "ok" or status == "partial" and r["text_excerpt"])]
    _require(not is_withheld_path(sid) and not is_secret_path(sid) and not any(r["metadata"].get("secret_hits") for r in known)
             and store.pixel_inspection(census, sid, locator or None) != "secret", "secret_refused")
    _require(found or not locator, "invalid_pointer", "place")
    seen = [sorted([r[n] for n in ("modality", "extractor_spec", "derived_digest", "obs_id")] for r in found)] if locator else source[:3]
    return MediaRef(*source[:3], locator, _digest([store.policy_digest, *seen])), bool(found)


def media_alive(census: MediaCensus, store: MediaObservationStore) -> Callable[[Sequence[Any]], bool]:
    """Whether a kept endpoint is still exactly what its pointer names in `census` and `store`."""
    specs = current_specs()

    def alive(key: Sequence[Any]) -> bool:
        try:
            return resolve_endpoint(census, store, media_pointer(key), specs)[0] == tuple(key)
        except ValueError:
            return False
    return alive


# ---------------------------------------------------------------------- PDF link destinations
def _finite(value: Any) -> float | None:
    number = float(value) if isinstance(value, (int, float)) else math.nan
    return round(number, 3) + 0.0 if math.isfinite(number) else None  # + 0.0 turns -0.0 into 0.0


def canonical_rect(rect: Any) -> list[float | None]:
    return [] if rect is None else [_finite(v) for v in rect]


def canonicalize_pdf_link(link_dict: Mapping[str, Any]) -> dict[str, Any]:
    """One entry of PyMuPDF's `page.get_links()` as plain tagged data that is equal whenever the destination is.
    Object numbers and names that a rewrite of the same file changes are left out."""
    kind, rect, to = link_dict.get("kind"), canonical_rect(link_dict.get("from")), link_dict.get("to")
    named = link_dict.get("nameddest") or link_dict.get("name") or link_dict.get("named")
    page = link_dict.get("page")
    where = {"page": page if type(page) is int else None, "zoom": _finite(link_dict.get("zoom")),
             "to": None if to is None or isinstance(to, str) else canonical_rect(to)}
    if kind == 2:  # LINK_URI
        return {"kind": "uri", "rect": rect, "uri": str(link_dict.get("uri") or "")}
    if kind == 1:  # LINK_GOTO
        return {"kind": "goto", "rect": rect, **where}
    if kind in (3, 5):  # LINK_LAUNCH, LINK_GOTOR
        return {"kind": "launch" if kind == 3 else "gotor", "rect": rect, "file": str(link_dict.get("file") or ""), **where,
                "named": to if isinstance(to, str) else named}
    if kind == 4:  # LINK_NAMED
        return {"kind": "named", "rect": rect, "name": str(named or "")}
    return {"kind": "unsupported", "raw_kind": kind if type(kind) is int else str(kind), "rect": rect}
