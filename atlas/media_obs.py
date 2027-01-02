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
from .traces import _MEDIA_PTR, MAX_SIDECAR_BYTES, Generation, MediaRef, _count, _hex, _require, _Sidecar, video_at, video_moment, video_span

MEDIA_SUFFIXES = {**dict.fromkeys(("png", "jpg", "jpeg", "webp"), "image"), "wav": "audio",
                  **dict.fromkeys(("mp4", "mkv", "webm"), "video"), "pdf": "pdf"}
OCR_PACKAGES = ("rapidocr", "rapidocr-onnxruntime")  # the current name of the package first, then its earlier one
MEDIA_POLICY_VERSION = "media_obs.v4"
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
# So for videos: how far each was measured, and what was measured of it, which lies in files of their own. One that is not
# finished has room set aside for the list of those files while it grows; it is shorter again once they are joined.
VIDEO_SCHEMA, MAX_VIDEO_PROGRESS_BYTES, VIDEO_ENTRY_BYTES, MAX_VIDEO_SHARDS = "atlas.video.v1", MAX_SIDECAR_BYTES * 3 // 16, 8192, 64
SPOKEN = ("audio_transcript", "video_transcript")  # what a speech model wrote; everything else is of `extractor_spec`
_SHED_FIRST = {"video_keyframe": 0, "pdf_page_ocr": 0, "audio_activity": 2, "pdf_annot_link": 2}  # any other: 1
_TIMED = {"audio_transcript": re.compile(r"audio:t=(0|[1-9][0-9]*)-([1-9][0-9]*)"),
          "video_transcript": re.compile(r"video:t=(0|[1-9][0-9]*)\.\.([1-9][0-9]*)")}
_NAME, _POINTER = re.compile(r"[a-z][a-z0-9_]{0,31}"), re.compile(r"mptr:[0-9a-f]{32}")
_DERIVED = ("modality", "locator", "text_excerpt", "semantic_objects", "acoustic_occurrences", "render_png_sha256")
_IDENTITY = ("source_id", "occurrence_id", "raw_sha256", "modality", "locator", "extractor_spec", "derived_digest")


def _with_gaps(state: Mapping[str, Any], more: Iterable[Sequence[Any]], name: str = "gaps") -> dict[str, Any]:
    """`state` with `more` gaps in the list `name`. Those that follow one another for the same reason become one."""
    gaps: list[list[Any]] = []
    for start, end, reason in sorted([*state[name], *map(list, more)]):
        if gaps and gaps[-1][1:] == [start, reason]:
            gaps[-1][1] = end
        else:
            gaps.append([start, end, reason])
    omitted = state.get(f"{name}_omitted", 0) + max(0, len(gaps) - MAX_STT_GAPS)
    return {**state, name: gaps[:MAX_STT_GAPS], **({f"{name}_omitted": omitted} if omitted else {})}


def _are_gaps(gaps: Any) -> bool:
    return isinstance(gaps, (list, tuple)) and all(
        len(g) == 3 and _count(g[0]) and _count(g[1]) and isinstance(g[2], str) and _NAME.fullmatch(g[2]) is not None for g in gaps)


def _are_shards(shards: Any, until: int) -> bool:
    """Whether these name files of rows in the order of their time, none of them beyond `until`."""
    at = 0
    for s in shards if isinstance(shards, (list, tuple)) else [{}]:
        if not (isinstance(s, Mapping) and set(s) == {"start_ms", "end_ms", "rows", "sha256"} and _hex(s["sha256"])
                and all(_count(s[n]) for n in ("start_ms", "end_ms", "rows")) and at <= s["start_ms"] < s["end_ms"] <= until
                and s["rows"] == -(-(s["end_ms"] - s["start_ms"]) // 1000)):
            return False
        at = s["end_ms"]
    return True


def _covers(start: int, until: int, spans: Iterable[tuple[int, int]]) -> bool:
    """Whether `spans` leave nothing out from `start` to `until`, and reach nowhere else."""
    at, inside = start, True
    for a, b in sorted(spans):
        inside = inside and start <= a < b <= until and a <= at
        at = max(at, b)
    return inside and at == until


def _is_video_state(at: Mapping[str, Any]) -> bool:
    """Whether a saved state of a video is one that `advance_video_temporal`, `restart_video_temporal` and `advance_video_stt` could
    have left. Which streams it has and when it begins is unknown only while nothing of it is measured."""
    begun = at["origin_us"] is not None
    return (at["schema"] == VIDEO_SCHEMA and isinstance(at["temporal_spec"], str) and isinstance(at["stt_spec"], str)
            and all(_count(at[n]) for n in ("duration_ms", "complete_until_ms", "stt_rate", "stt_samples", "stt_next_sample"))
            and (type(at["origin_us"]) is int and _count(at["video_stream"]) if begun else
                 at["video_stream"] is at["audio_stream"] is None and not (at["complete_until_ms"] or at["complete"] or at["shards"]))
            and at["stt_rate"] > 0 and all(type(at[n]) is bool for n in ("complete", "stt_complete"))
            and all(at[n] is None or _count(at[n]) for n in ("audio_stream", "stt_context_sample"))
            and all(_are_gaps(at[n]) and _count(at.get(f"{n}_omitted", 0)) for n in ("gaps", "stt_gaps"))
            and _are_shards(at["shards"], at["complete_until_ms"]))


def _touches(locator: str, span: tuple[int, int], slack: int = 0) -> bool:
    """Whether a place in a video, the whole of it, a moment or a span, has any part in `span`. A moment may be up to `slack`
    milliseconds outside. Whatever cannot be told to be a moment or a span counts as the whole."""
    if (at := video_moment(locator)) is not None:
        return span[0] - slack <= at < span[1] + slack
    start, end = video_span(locator) or (0, math.inf)
    return start < span[1] and end > span[0]


def secret_touches(ms: int, span: tuple[int, int]) -> bool:
    """Whether a secret seen in the picture of `ms` may be in `span`. A moment is the whole millisecond its picture begins in, but some
    were once rounded to the nearest: those at its very edges count, so that no such secret is ever shown."""
    return _touches(video_at(ms), span, 1)


def _blind(at: Mapping[str, Any], span: tuple[int, int]) -> bool:
    """Whether it is known that all of `span` is missing from both the pictures and the sound of a video, or from what it has of them."""
    lost = {why: [(max(a, span[0]), min(b, span[1])) for a, b, reason in at["gaps"] if reason == why] for why in ("no_video", "no_audio")}
    if at["audio_stream"] is None:
        lost["no_audio"] = [span]
    both = [(max(a, c), min(b, d)) for a, b in lost["no_video"] for c, d in lost["no_audio"]]
    return _covers(*span, [(a, b) for a, b in both if a < b])


def _digest(value: Any) -> str:
    return hashlib.sha256(canonical_json(value)).hexdigest()


def _derived_digest(record: Mapping[str, Any]) -> str:
    """The digest of what an observation says. One that sums up the measurements of a video says nothing that can be checked
    without them, so it is bound also to how they were made and to the very files they are in."""
    said = {name: record[name] for name in _DERIVED}
    if record["modality"] == "video_temporal":
        said |= {name: record["metadata"][name] for name in ("temporal_spec", "shard_sha256")}
    return _digest(said)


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

    def rebind(self, generation: Generation) -> None:
        """Bind to a non-regressing successor `generation` in the same lineage without changing entries."""
        generation.cursor  # raises before anything changes
        _require(
            generation.lineage == self.generation.lineage and generation[1:3] >= self.generation[1:3],
            "generation_mismatch",
            "rebind requires a non-regressing successor generation in the same lineage",
        )
        self.generation = generation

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
    says how far an audio file was transcribed, and by what: another `stt_spec` begins again, and changes nothing else.
    `video_temporal_progress` says both of a video: how far its pictures and sound were measured, where the rows are, and how far
    it was transcribed. That its keyframes were read is in `page_progress`, and says nothing of either."""
    FILENAME, SCHEMA = "media_obs.v1.json", "atlas.media_obs.v1"
    _SAVED = ("observations", "page_sig_hints", "page_progress", "pixel_verdicts", "next_seq",
              "shed_records", "transcript_progress", "video_temporal_progress")

    def __init__(self, generation: Generation, *, policy_digest: str = POLICY_DIGEST):
        super().__init__(generation)
        self.policy_digest, self.next_seq, self.shed_records = policy_digest, 0, 0
        self.observations: dict[str, dict[str, Any]] = {}  # obs_id -> record
        self.page_sig_hints: dict[str, dict[str, str]] = {}  # source_id -> {page: signature}
        self.page_progress: dict[str, list[Any]] = {}  # source_id -> [occurrence_id, raw_sha256, pages done]
        self.pixel_verdicts: dict[str, list[Any]] = {}  # source_id -> [occurrence_id or None, raw_sha256, {locator: verdict}]
        # source_id -> [occurrence_id, raw_sha256, {stt_spec, rate, samples, next_sample, context_sample, gaps, gaps_omitted?}]
        self.transcript_progress: dict[str, list[Any]] = {}
        # source_id -> [occurrence_id, raw_sha256, {schema, temporal_spec, duration_ms, origin_us, video_stream, audio_stream,
        # complete_until_ms, complete, shards, gaps, stt_spec, stt_rate, stt_samples, stt_next_sample, stt_context_sample, stt_gaps,
        # stt_complete, gaps_omitted?, stt_gaps_omitted?}]
        self.video_temporal_progress: dict[str, list[Any]] = {}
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
                 and (modality not in SPOKEN or (span := _TIMED[modality].fullmatch(locator)) and int(span[1]) < int(span[2])),
                 "invalid_observation")
        meta = dict(metadata or {})
        _require(modality != "video_temporal" or isinstance(meta.get("temporal_spec"), str) and (shas := meta.get("shard_sha256"))
                 and isinstance(shas, (list, tuple)) and all(map(_hex, shas)), "invalid_observation")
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
        record["derived_digest"] = _derived_digest(record)
        record["obs_id"] = _digest([record[name] for name in _IDENTITY])[:24]
        place = [record[name] for name in _IDENTITY[3:6]]
        self._drop([i for i in self.source_index.get(source.source_id, ())
                    if [self.observations[i][name] for name in _IDENTITY[3:6]] == place])
        self.observations[record["obs_id"]] = record
        self.source_index.setdefault(source.source_id, set()).add(record["obs_id"])
        hits = meta.get("secret_hits")
        whole = meta.get("pixels_inspected") is True and meta.get("full_page_inspected") is True
        if source.modality != "audio" and modality not in SPOKEN and (hits or hits == 0 and whole):  # a sound has no pixels
            verdicts = self.pixel_verdicts.get(source.source_id)
            if verdicts is None or verdicts[1] != source.raw_sha256 or verdicts[0] not in (None, source.occurrence_id):
                verdicts = self.pixel_verdicts[source.source_id] = [*source[1:3], {}]
            elif verdicts[0] is None:
                verdicts[0] = source.occurrence_id  # bind secrets preserved by a cold load to this occurrence
            if verdicts[2].get(locator) != "secret":  # a later reading that misses it does not remove it
                verdicts[2][locator] = "secret" if hits else "clean"
        self.next_seq += 1
        return record["obs_id"]

    def note_secret_pixels(self, census: MediaCensus, source: MediaSource, locators: Iterable[str]) -> None:
        """Remember that a secret was seen at these places of a current file, whatever else was or will be read of it."""
        self._check(census, source)
        known = self.pixel_verdicts.get(source.source_id)
        held = known[2] if known and known[1] == source.raw_sha256 and known[0] in (None, source.occurrence_id) else {}
        self.pixel_verdicts[source.source_id] = [*source[1:3], {**held, **dict.fromkeys(locators, "secret")}]

    def spoken_spec(self, source: MediaSource, base: str | None = None) -> str | None:
        """What the transcript of a video must have been made by if `base`, or without one what is installed now, transcribes speech; None
        while that is not known. Searching, opening and recording all ask this, so none of them tells of speech that another withholds."""
        from .media_worker import video_stt_spec

        at = self.video_entry(source)
        if at is None or at["origin_us"] is None:
            return None
        return video_stt_spec(at["audio_stream"], at["origin_us"], base)

    def video_spans(self, source: MediaSource) -> list[tuple[int, int]]:
        """The parts of a current video of which there are measurements, made as they are now, each without a break."""
        from .temporal import covered_spans, temporal_spec

        at = self.video_temporal_state(source, temporal_spec())
        return covered_spans(at["shards"]) if at else []

    def span_shards(self, source: MediaSource, span: tuple[int, int], temporal_spec: str) -> list[str] | None:
        """The digests of the files that hold what was measured of a part of a video; None unless that is all of it, and
        something could be seen or heard there."""
        at = self.video_temporal_state(source, temporal_spec)
        held = [s for s in at["shards"] if s["start_ms"] < span[1] and s["end_ms"] > span[0]] if at else []
        whole = at and span[1] <= at["duration_ms"] and _covers(*span, [(max(s["start_ms"], span[0]), min(s["end_ms"], span[1])) for s in held])
        return [s["sha256"] for s in held] if whole and not _blind(at, span) else None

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
        self.video_temporal_progress = {s: p for s, p in self.video_temporal_progress.items() if census.is_active(s, *p[:2])}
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

    # --- videos
    def video_entry(self, source: MediaSource) -> dict[str, Any] | None:
        """All that is known of how far exactly these bytes were read, by whatever specification. Not to be changed."""
        entry = self.video_temporal_progress.get(source.source_id)
        return entry[2] if entry and tuple(entry[:2]) == source[1:3] else None

    def video_temporal_state(self, source: MediaSource, temporal_spec: str) -> dict[str, Any] | None:
        """How far exactly these bytes were measured by `temporal_spec`; None if not at all. Not to be changed."""
        now = self.video_entry(source)
        return now if now and now["temporal_spec"] == temporal_spec else None

    def video_overflow(self, source: MediaSource) -> bool:
        """Whether there is no room to follow this video as well. Those already followed go on."""
        return source.source_id not in self.video_temporal_progress and VIDEO_ENTRY_BYTES + sum(
            len(json.dumps([sid, entry])) + STT_ENTRY_BYTES if entry[2]["complete"] else VIDEO_ENTRY_BYTES
            for sid, entry in self.video_temporal_progress.items()) > MAX_VIDEO_PROGRESS_BYTES

    def advance_video_temporal(self, census: MediaCensus, source: MediaSource, *, temporal_spec: str, task_start_ms: int,
                               complete_until_ms: int, duration_ms: int, origin_us: int, video_stream: int, audio_stream: int | None,
                               complete: bool, shard: Mapping[str, Any] | None, gaps: Sequence[Sequence[Any]] = (), stt_spec: str,
                               stt_rate: int, stt_samples: int) -> None:
        """Note that a current video was measured from `task_start_ms`, which must be where it was left, to `complete_until_ms`. The
        rows are in `shard`, a file that the caller has checked; `gaps` are the `[start_ms, end_ms, reason]` of which nothing is
        known. Together they must leave out nothing. Only `complete` ever says that there is no more to come. `stt_samples` is how
        much sound there is to transcribe, 0 while that is not known, and `stt_spec` identifies how it is by now: what was
        transcribed by another one is forgotten."""
        self._check(census, source)
        known = self.video_entry(source)
        now = known if known and known["temporal_spec"] == temporal_spec else None
        _require(source.modality == "video" and isinstance(temporal_spec, str) and task_start_ms == (now["complete_until_ms"] if now else 0)
                 and not (now and now["complete"]) and _count(complete_until_ms) and type(complete) is bool
                 and (complete_until_ms > task_start_ms or complete and complete_until_ms == task_start_ms)
                 and (not complete or duration_ms <= complete_until_ms)
                 and (now is None or now["origin_us"] is None or (now["origin_us"], now["video_stream"], now["audio_stream"]) == (origin_us, video_stream, audio_stream))
                 and (shard is None or shard["start_ms"] == task_start_ms) and _are_gaps(gaps)
                 and _covers(task_start_ms, complete_until_ms, [*([(shard["start_ms"], shard["end_ms"])] if shard else []),
                                                                *((a, b) for a, b, _ in gaps)]), "invalid_progress")
        _require(known is not None or not self.video_overflow(source), "too_many_videos")
        if known is None or known["stt_spec"] != stt_spec:
            known = {"stt_spec": stt_spec, "stt_rate": stt_rate, "stt_samples": 0, "stt_next_sample": 0,
                     "stt_context_sample": None, "stt_gaps": [], "stt_complete": audio_stream is None}
        samples = max(known["stt_samples"], stt_samples)  # it never becomes less than what may be transcribed already
        fresh = {"schema": VIDEO_SCHEMA, "temporal_spec": temporal_spec, "shards": [], "gaps": []}
        after = _with_gaps({
            **{k: v for k, v in (now or fresh).items() if not k.startswith("stt_")}, **{k: v for k, v in known.items() if k.startswith("stt_")},
            "origin_us": origin_us, "video_stream": video_stream, "audio_stream": audio_stream, "complete": complete,
            "complete_until_ms": complete_until_ms, "duration_ms": max(duration_ms, complete_until_ms), "stt_samples": samples,
            "shards": [*(now or fresh)["shards"], *([dict(shard)] if shard else [])],
            "stt_complete": audio_stream is None or known["stt_next_sample"] >= samples > 0 or complete and not samples}, gaps)
        _require(_is_video_state(after) and len(after["shards"]) <= MAX_VIDEO_SHARDS, "invalid_progress")
        self._drop([i for i in self.source_index.get(source.source_id, ())
                    if self.observations[i]["modality"] == "video_transcript" and self.observations[i]["extractor_spec"] != stt_spec])
        self.video_temporal_progress[source.source_id] = [*source[1:3], after]

    def replace_video_shards(self, census: MediaCensus, source: MediaSource, temporal_spec: str, shards: Sequence[Mapping[str, Any]]) -> None:
        """Name other files for the same rows of a current video, after they were joined."""
        self._check(census, source)
        now = self.video_temporal_state(source, temporal_spec)
        _require(now and _are_shards(shards, now["complete_until_ms"])
                 and sum(s["rows"] for s in shards) == sum(s["rows"] for s in now["shards"]), "invalid_progress")
        self.video_temporal_progress[source.source_id] = [*source[1:3], {**now, "shards": [dict(s) for s in shards]}]

    def restart_video_temporal(self, source_id: str, temporal_spec: str) -> None:
        """Forget what was measured of a video, also when it begins and which streams it has: it is measured again from its beginning.
        What was transcribed stays, and is gone on with if that then turns out to be the same."""
        entry = self.video_temporal_progress[source_id]
        self.video_temporal_progress[source_id] = [*entry[:2], {
            **{k: v for k, v in entry[2].items() if k != "gaps_omitted"}, "temporal_spec": temporal_spec, "complete_until_ms": 0,
            "complete": False, "shards": [], "gaps": [], "duration_ms": 0, "origin_us": None, "video_stream": None, "audio_stream": None}]

    def retire_video_temporal(self, temporal_spec: str) -> None:
        """Forget all measurements that were not made by `temporal_spec`."""
        for sid in [s for s, entry in self.video_temporal_progress.items() if entry[2]["temporal_spec"] != temporal_spec]:
            self.restart_video_temporal(sid, temporal_spec)

    def video_shards(self) -> Iterable[tuple[str, tuple[str, int, str], str, dict[str, Any]]]:
        """`(source_id, identity, temporal_spec, shard)` of every file of rows that is in use; any other may be deleted."""
        for sid, (occurrence_id, sha, at) in self.video_temporal_progress.items():
            for shard in at["shards"]:
                yield sid, (sid, occurrence_id, sha), at["temporal_spec"], shard

    def video_stt_state(self, source: MediaSource) -> dict[str, Any] | None:
        """How far the sound of exactly these bytes was transcribed, in the terms of `transcript_state`; None while it is not known
        how much of it there is, or if there is none."""
        now = self.video_entry(source)
        if now is None or now["audio_stream"] is None or not now["stt_samples"]:
            return None
        return {"stt_spec": now["stt_spec"], "rate": now["stt_rate"], "samples": now["stt_samples"], "next_sample": now["stt_next_sample"],
                "context_sample": now["stt_context_sample"], "gaps": now["stt_gaps"],
                **({"gaps_omitted": now["stt_gaps_omitted"]} if "stt_gaps_omitted" in now else {})}

    def advance_video_stt(self, census: MediaCensus, source: MediaSource, stt_spec: str, *, next_sample: int,
                          context_sample: int | None, gaps: Sequence[Sequence[Any]] = ()) -> None:
        """As `advance_transcript`, for the sound of a video."""
        self._check(census, source)
        now = self.video_stt_state(source)
        _require(now and now["stt_spec"] == stt_spec and _count(next_sample) and now["next_sample"] < next_sample <= now["samples"]
                 and (context_sample is None or _count(context_sample) and context_sample < next_sample) and _are_gaps(gaps),
                 "invalid_progress")
        self.video_temporal_progress[source.source_id] = [*source[1:3], {
            **_with_gaps(self.video_entry(source), gaps, "stt_gaps"), "stt_next_sample": next_sample,
            "stt_context_sample": context_sample, "stt_complete": next_sample >= now["samples"]}]

    def retire_transcripts(self, stt_spec: str, video_spec: Callable[[int | None, int], str] | None = None) -> None:
        """Forget every transcript that was not made by `stt_spec`, so that those recordings are transcribed again. That of a video
        must be of `video_spec(audio_stream, origin_us)`; while these are not known it waits for `advance_video_temporal` to
        compare it. What was measured of a video stays."""
        wanted = {sid: at["stt_spec"] if at["origin_us"] is None else video_spec(at["audio_stream"], at["origin_us"]) if video_spec else stt_spec
                  for sid, (*_, at) in self.video_temporal_progress.items()}
        self._drop([i for i, r in self.observations.items() if r["modality"] in SPOKEN and r["extractor_spec"] != (
            wanted.get(r["source_id"], stt_spec) if r["modality"] == "video_transcript" else stt_spec)])
        for sid, (*bound, at) in list(self.video_temporal_progress.items()):
            if at["stt_spec"] != wanted[sid]:
                self.video_temporal_progress[sid] = [*bound, {
                    **{k: v for k, v in at.items() if k != "stt_gaps_omitted"}, "stt_spec": wanted[sid], "stt_next_sample": 0,
                    "stt_context_sample": None, "stt_gaps": [],
                    "stt_complete": at["audio_stream"] is None or at["complete"] and not at["stt_samples"]}]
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
        is never `clean`: name a page. Nor is a span of a video, for the few pictures of it that were read say nothing of the
        others: it is `secret` if any of them that is in it, or at its very edge, is. Only `clean` lets a caller tell the renderer `full_page_inspected=True`."""
        self._check(active_census)
        verdicts = self.pixel_verdicts.get(source_id)
        if verdicts is None:
            return None
        current = active_census.sources.get(source_id)
        exact = active_census.is_active(source_id, *verdicts[:2])
        preserved = verdicts[0] is None and current is not None and current.raw_sha256 == verdicts[1]
        if not (exact or preserved):
            return None
        if locator is not None and (span := video_span(locator)):
            return "secret" if any(v == "secret" and _touches(place, span, 1) for place, v in verdicts[2].items()) else None
        found = [v for place, v in verdicts[2].items() if locator in (None, place)]
        if "secret" in found:
            return "secret"
        return "clean" if exact and found and (locator is not None or media_modality(source_id) != "pdf") else None

    def search(self, query: str, active_census: MediaCensus, k: int = 8,
               admits: Callable[[MediaSource], bool] = lambda source: True, *, stt_spec: str | None = None) -> list[dict[str, Any]]:
        """The best `k` observations by weighted word match, oldest first among equals, each with its `score` and
        the `media_ptr` of its source.
        Only observations of files that `active_census` still lists, and that `admits` lets through, are considered, and of what was said
        in videos only that of `spoken_spec`, for `stt_spec` or what is installed now: nothing else could be opened. A window
        of a recording or of a video is found by what was said in it; the name of the file finds it as a whole. What was said in a video
        also has `ptr_id`, a pointer to a part of it that can be shown, and if that is not all of it `subwindow_ptr_ids`, to every such
        part. As it is not known when a word was said, the first is of the part in which it is if the words are spread evenly, or the
        nearest that can be opened. If there is none, `ptr_id` is that of the whole file."""
        from .chunk import tokenize_generic

        self._check(active_census)
        terms = list(dict.fromkeys(tokenize_generic(query)))[:MAX_QUERY_TERMS]
        spoken = {sid: self.spoken_spec(active_census.sources[sid], stt_spec) for sid in self.video_temporal_progress if sid in active_census.sources}
        texts = {i: "\n".join(("" if r["modality"] in (*SPOKEN, "video_keyframe") else r["source_id"], r["text_excerpt"],
                               *_strings(r["semantic_objects"]))).lower()
                 for i, r in self.observations.items() if active_census.is_active(*(r[n] for n in _IDENTITY[:3]))
                 and (r["modality"] != "video_transcript" or r["extractor_spec"] == spoken.get(r["source_id"]))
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
                 "media_ptr": (source := active_census.sources[self.observations[i]["source_id"]]).pointer,
                 **(self._where_said(source, self.observations[i], terms) if self.observations[i]["modality"] == "video_transcript" else {})}
                for i in best]

    def _where_said(self, source: MediaSource, record: Mapping[str, Any], terms: Sequence[str]) -> dict[str, Any]:
        from .temporal import subwindows, temporal_spec

        parts, text, spec = subwindows(*video_span(record["locator"]), self.video_spans(source)), record["text_excerpt"].lower(), temporal_spec()
        pointers = {i: f"{source.pointer}#video:t={a}..{b}" for i, (a, b) in enumerate(parts) if self.span_shards(source, (a, b), spec)}
        if not pointers:
            return {"ptr_id": source.pointer}
        share = min((m.start() / len(text) for t in terms if (m := re.search(rf"(?<![a-z0-9_]){re.escape(t)}(?![a-z0-9_])", text))), default=0.0)
        nearest = min(pointers, key=lambda i: abs(i - int(share * len(parts))))
        return {"ptr_id": pointers[nearest], **({"subwindow_ptr_ids": [*pointers.values()]} if len(pointers) > 1 else {})}

    def _doc(self) -> dict[str, Any]:
        """Without the progress of recordings or videos when that is empty, as in every file saved before it existed: such a file
        must still check out byte for byte, or the secrets it knows of would be lost."""
        return {name: value for name, value in super()._doc().items()
                if value or name not in ("transcript_progress", "video_temporal_progress")}

    def _restore(self, doc: Mapping[str, Any]) -> None:
        from .snapshot import is_withheld_path

        doc = {"transcript_progress": {}, "video_temporal_progress": {}, **doc}
        for sid, (occurrence_id, sha, at) in doc["video_temporal_progress"].items():
            _require(_count(occurrence_id) and _hex(sha) and not is_withheld_path(sid) and _is_video_state(at), "damaged")
        for occurrence_id, sha, at in doc["transcript_progress"].values():
            _require(_count(occurrence_id) and _hex(sha) and isinstance(at["stt_spec"], str) and isinstance(at["gaps"], list)
                     and all(_count(at[n]) for n in ("rate", "samples", "next_sample")) and at["rate"] > 0
                     and _count(at.get("gaps_omitted", 0))
                     and (at["context_sample"] is None or _count(at["context_sample"])), "damaged")
        for obs_id, r in doc["observations"].items():
            _require(r["obs_id"] == obs_id == _digest([r[n] for n in _IDENTITY])[:24] and r["trust_tier"] == TRUST_TIER
                     and r["derived_digest"] == _derived_digest(r) and _count(r["seq"])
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
        pages are read again. A `secret` verdict never goes, nor how far a recording or a video was read."""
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
                if record["modality"] in SPOKEN:
                    spoken = record["modality"] == "audio_transcript"
                    progress = self.transcript_progress if spoken else self.video_temporal_progress
                    if entry := progress.get(record["source_id"]):
                        span = [*map(int, _TIMED[record["modality"]].fullmatch(record["locator"]).groups()), "not_kept"]
                        progress[record["source_id"]] = [*entry[:2], _with_gaps(entry[2], [span], "gaps" if spoken else "stt_gaps")]
            self._drop(doomed)
            self.shed_records += count
        else:
            self.page_progress = {}
            self.pixel_verdicts = self._secret_verdicts()


# ---------------------------------------------------------------------- endpoints of recorded findings
def media_pointer(key: Sequence[Any]) -> str:
    """The pointer of the place in media that `key`, a `MediaRef` or what was kept of one, names."""
    return MediaSource(*key[:3], 0, "").pointer + (f"#{key[3]}" if key[3] else "")


def current_specs() -> tuple[str, str, str]:
    """What media are read by now, what transcribes speech, and what measures videos. For speech in a video see `video_stt_spec`, which is
    made from the second."""
    from .media_worker import extractor_spec, stt_spec
    from .temporal import temporal_spec

    return extractor_spec(), stt_spec(), temporal_spec()


def resolve_endpoint(census: MediaCensus | None, store: MediaObservationStore | None, pointer: str,
                     specs: tuple[str, str, str] | None = None) -> tuple[MediaRef, bool]:
    """What a media pointer names now, and whether anything was read there. It reads no file and changes nothing. TraceError
    `stale_media_pointer` once those bytes are not current, `secret_refused` where a secret was found, else `invalid_pointer`: also
    for a PDF without a page, and for a place in a file of which there is no current observation, made by `specs` and with success. A
    span of a video is a place if all of it was measured, whether or not anything was recognized or said in it. It is known by the
    very files the measurements are in and by what is said in it, so it ends with either."""
    from ._open_guard import is_secret_path
    from .snapshot import is_withheld_path

    match, specs = _MEDIA_PTR.fullmatch(pointer), specs or current_specs()
    _require(match and census is not None and store is not None, "invalid_pointer", "media")
    source, locator = census.resolve(match[1]), match[2] or ""
    (sid, *_), (kind, _, at) = source, locator.partition(":")
    _require(census.is_active(*source[:3]), "stale_media_pointer")
    _require(kind in ("", source.modality) and (kind != "audio" or int.__lt__(*map(int, at[2:].split("-")))), "invalid_pointer", "place")
    _require(kind or source.modality != "pdf", "invalid_pointer", "page")
    span = video_span(locator)
    _require(span or ".." not in locator, "invalid_pointer", "place")
    known = [r for r in map(store.observations.__getitem__, store.source_index.get(sid, ()))
             if tuple(r[n] for n in _IDENTITY[:3]) == source[:3] and r["modality"].partition("_")[0] == source.modality
             and (_touches(r["locator"], span) and r["locator"] != "video" if span else locator in ("", r["locator"]))]
    by = {"audio_transcript": specs[1], "video_transcript": store.spoken_spec(source, specs[1])}
    found = [r for r in known if r["extractor_spec"] == by.get(r["modality"], specs[0]) and (
        (status := r["metadata"].get("ocr_status", "ok")) == "ok" or status == "partial" and r["text_excerpt"])]
    _require(not is_withheld_path(sid) and not is_secret_path(sid) and not any(r["metadata"].get("secret_hits") for r in known)
             and store.pixel_inspection(census, sid, locator or None) != "secret", "secret_refused")
    if span:
        shards = store.span_shards(source, span, specs[2])
        _require(shards, "invalid_pointer", "place")
        said = sorted([r["extractor_spec"], r["derived_digest"]] for r in found if r["modality"] == "video_transcript")
        return MediaRef(*source[:3], locator, _digest([store.policy_digest, *source[:3], specs[2], shards, *([said] if said else [])])), True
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
