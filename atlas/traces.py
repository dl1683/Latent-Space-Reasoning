"""Bounded usage traces and a change journal, each a sidecar bound to one exact snapshot generation.

A sidecar that is missing, damaged, oversized or bound to another generation loads empty and says so in
`load_status`; it is never partly trusted. Neither class locks: the owner serializes calls. Only the standard
library is imported until a call needs the snapshot's path, credential or file-replace rules.
"""
from __future__ import annotations

import copy
import hashlib
import json
import posixpath
import re
from collections import deque
from collections.abc import Set
from datetime import datetime, timezone
from itertools import combinations, product
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, NamedTuple, Sequence

MAX_UNITS, MAX_EDGES, MAX_DEGREE, MAX_CONFLICTS, MAX_NOTES, MAX_EVENT_IDS = 8192, 4096, 8, 256, 128, 1024
MAX_EVENT_UNITS, MAX_SUMMARY_CHARS, MAX_TRANSITIONS, MAX_SIDECAR_BYTES = 20, 300, 64, 5 * 1024 * 1024 - 1
MAX_VERIFIED_OPENS = 512  # sources one session is remembered to have opened
MAX_BUFFERED_SESSIONS, MAX_LOCATORS = 64, 64  # locators or pointer ids of one changed source; more say "unknown"
ALPHA_FAST, ALPHA_SLOW = 0.2, 0.02
UNIT_ALPHAS = (ALPHA_FAST, ALPHA_SLOW, ALPHA_FAST)  # access_fast, access_slow, inhibit_fast
_HEX64 = re.compile(r"[0-9a-f]{64}")
_PTR_ID = re.compile(r"p_[0-9a-f]{12}_(0|[1-9][0-9]*)")
_MEDIA_PTR = re.compile(r"(mptr:[0-9a-f]{32})(?:#(pdf:page=(0|[1-9][0-9]{0,6})|video:t=[0-9]{1,9}\.[0-9]{3}|"
                        r"video:t=(?:0|[1-9][0-9]{0,8})\.\.[1-9][0-9]{0,8}|"
                        r"audio:t=(?:0|[1-9][0-9]{0,7})-[1-9][0-9]{0,7}))?")
_VIDEO_SPAN = re.compile(r"video:t=(0|[1-9][0-9]{0,8})\.\.([1-9][0-9]{0,8})")
_VIDEO_MOMENT = re.compile(r"video:t=([0-9]+)(?:\.([0-9]+))?")
_CURSOR = re.compile(r"([0-9a-f]{1,64}):(0|[1-9][0-9]*):(0|[1-9][0-9]*):([0-9a-f]{16})")


class TraceError(ValueError):
    """Fail-closed rejection; `reason` is a stable machine-readable code."""

    def __init__(self, reason: str, detail: str = ""):
        super().__init__(f"{reason}: {detail}" if detail else reason)
        self.reason = reason


def _require(ok: Any, reason: str, detail: str = "") -> None:
    if not ok:
        raise TraceError(reason, detail)


def _hex(v: Any) -> bool:
    return isinstance(v, str) and _HEX64.fullmatch(v) is not None


def _count(v: Any) -> bool:
    return type(v) is int and v >= 0


def make_gen_cursor(lineage: str, epoch_id: int, data_version: int, manifest_sha256: str) -> str:
    _require(_hex(manifest_sha256), "invalid_generation", "the generation has no committed manifest")
    cursor = f"{lineage}:{epoch_id}:{data_version}:{manifest_sha256[:16]}"
    _require(_CURSOR.fullmatch(cursor), "invalid_generation")
    return cursor


def parse_gen_cursor(cursor: Any) -> tuple[str, int, int, str]:
    """`(lineage, epoch_id, data_version, manifest_sha256[:16])`."""
    m = _CURSOR.fullmatch(cursor) if isinstance(cursor, str) else None
    _require(m, "invalid_cursor")
    return m[1], int(m[2]), int(m[3]), m[4]


def make_ptr_id(gen_cursor: str, index: int) -> str:
    """Opaque pointer id naming one result slot of one generation."""
    _require(parse_gen_cursor(gen_cursor) and _count(index), "invalid_pointer_index")
    return f"p_{hashlib.sha256(gen_cursor.encode()).hexdigest()[:12]}_{index}"


class Generation(NamedTuple):
    lineage: str
    epoch_id: int
    data_version: int
    manifest_sha256: str  # all 64 hex digits; the cursor shows 16

    @classmethod
    def of(cls, snapshot: Any) -> "Generation":
        """Generation of an `AtlasSnapshot` or an engine pin; rejected unless it is a committed one."""
        lineage, manifest = ((snapshot.snapshot_lineage_id, snapshot.loaded_manifest_sha256)
                             if hasattr(snapshot, "loaded_manifest_sha256")
                             else (snapshot.lineage_id, snapshot._loaded_manifest_sha256))
        gen = cls(str(lineage), int(snapshot.epoch_id), int(snapshot.data_version), str(manifest))
        gen.cursor  # raises when nothing was committed
        return gen

    @property
    def cursor(self) -> str:
        return make_gen_cursor(*self)


class UnitRef(NamedTuple):
    """Canonical unit identity (the first four fields), then the source identity it was read under."""
    source_id: str
    unit_id: int
    occurrence: int
    span_digest: str
    file_sha256: str
    extractor_spec_sha256: str = ""


class MediaRef(NamedTuple):
    """Canonical identity of a media file, or of one place in it, as `media_obs.resolve_endpoint` found it."""
    source_id: str
    occurrence_id: int
    raw_sha256: str
    locator: str  # "" for the file as a whole
    observation_digest: str


def video_span(locator: str) -> tuple[int, int] | None:
    """The `(start_ms, end_ms)` that `locator` names in a video, None if it names anything else or no time at all."""
    match = _VIDEO_SPAN.fullmatch(locator)
    return span if match and (span := (int(match[1]), int(match[2])))[0] < span[1] else None


def video_moment(locator: str) -> int | None:
    """The whole milliseconds that `locator` names in a video, from its digits alone: no fraction in binary is ever involved."""
    match = _VIDEO_MOMENT.fullmatch(locator)
    return int(match[1]) * 1000 + int((match[2] or "").ljust(3, "0")[:3]) if match else None


def video_at(ms: int) -> str:
    """The locator of a moment in a video, of which `video_moment` gives `ms` back."""
    return f"video:t={ms // 1000}.{ms % 1000:03d}"


def endpoint_key(ref: UnitRef | MediaRef) -> tuple[Any, ...]:
    """What is kept of an endpoint: four fields name a passage, five a place in a media file."""
    return ref if isinstance(ref, MediaRef) else ref[:4]


def _is_endpoint(key: Sequence[Any]) -> bool:
    if len(key) not in (4, 5) or not (isinstance(key[0], str) and key[0] and "\0" not in key[0] and _count(key[1])):
        return False
    return _count(key[2]) and _hex(key[3]) if len(key) == 4 else _hex(key[2]) and _hex(key[4]) and (
        key[3] == "" or isinstance(key[3], str) and _MEDIA_PTR.fullmatch(f"mptr:{'0' * 32}#{key[3]}") is not None
        and (".." not in key[3] or video_span(key[3]) is not None))


def _order(key: Any) -> Any:
    """Keys of passages and of media cannot be compared with each other, so passages come first."""
    return (len(key), key) if isinstance(key, tuple) else key


class _Sidecar:
    """Persistence shared by both files: full generation, payload digest, size cap, atomic replace."""
    FILENAME, SCHEMA, _SAVED, policy_digest = "", "", (), ""

    def __init__(self, generation: Generation):
        generation.cursor  # raises for an uncommitted generation
        self.generation, self.load_status = generation, "new"
        self._loaded_sha256 = ""  # of the whole file, if this was loaded from one that is intact

    def _doc(self) -> dict[str, Any]:
        return {name: getattr(self, name) for name in self._SAVED}

    def _restore(self, doc: Mapping[str, Any]) -> None:
        vars(self).update({name: doc[name] for name in self._SAVED})

    def _encode(self) -> bytes:
        head = {"schema": self.SCHEMA, "generation": list(self.generation), "policy_digest": self.policy_digest}
        text = json.dumps({**head, **self._doc()}, sort_keys=True, separators=(",", ":"), allow_nan=False)
        return f'{{"payload":{text},"sha256":"{hashlib.sha256(text.encode()).hexdigest()}"}}\n'.encode("ascii")

    def save(self, index_dir: str | Path) -> None:
        """Atomically replace the sidecar, first shedding its weakest or oldest records if it is over the cap.
        TraceError `oversized`, with the old file left alone, when there is nothing more to shed."""
        from .snapshot import write_sidecar_atomic

        size = None
        while len(data := self._encode()) > MAX_SIDECAR_BYTES:
            _require(size is None or len(data) < size, "oversized")
            size = len(data)
            self._shed()
        write_sidecar_atomic(Path(index_dir) / self.FILENAME, data)

    def is_saved(self) -> bool:
        """Whether saving would only write the very bytes that this was loaded from."""
        return bool(self._loaded_sha256) and hashlib.sha256(self._encode()).hexdigest() == self._loaded_sha256

    @classmethod
    def load(cls, index_dir: str | Path, generation: Generation, **options: Any) -> Any:
        """The saved store if the file is intact and bound to exactly `generation`, else an empty one."""
        store, path = cls(generation, **options), Path(index_dir) / cls.FILENAME
        try:
            with open(path, "rb") as fh:
                raw = fh.read(MAX_SIDECAR_BYTES + 1)  # never more, even if the file grows meanwhile
            _require(len(raw) <= MAX_SIDECAR_BYTES, "oversized")
            doc = json.loads(raw)["payload"]
            _require((doc["schema"], doc["generation"]) == (cls.SCHEMA, list(generation)), "generation_mismatch")
            _require(doc["policy_digest"] == store.policy_digest, "policy_mismatch")
            store._restore(doc)
            _require(store._encode() == raw, "damaged")  # covers the digest and every byte of the payload
            store.load_status, store._loaded_sha256 = "ok", hashlib.sha256(raw).hexdigest()
        except (OSError, ValueError, TypeError, LookupError, AttributeError, RecursionError) as exc:
            store = cls(generation, **options)  # nothing half-restored survives
            store.load_status = ("missing" if isinstance(exc, FileNotFoundError)
                                 else exc.reason if isinstance(exc, TraceError) else "damaged")
        return store


def _validate_uid_remap(uid_remap: Mapping[int, int]) -> dict[int, int]:
    """Validate an explicit old_uid -> new_uid compaction map (strict ints, injective on active targets)."""
    _require(isinstance(uid_remap, Mapping), "invalid_uid_remap", "uid_remap must be a mapping")
    validated: dict[int, int] = {}
    seen_targets: set[int] = set()
    for old_uid, new_uid in uid_remap.items():
        _require(
            type(old_uid) is int and old_uid >= 0 and type(new_uid) is int and new_uid >= -1,
            "invalid_uid_remap",
            "uid_remap entries must be exact int old_uid>=0 -> new_uid>=-1",
        )
        if new_uid >= 0:
            _require(new_uid not in seen_targets, "invalid_uid_remap", f"duplicate target uid {new_uid}")
            seen_targets.add(new_uid)
        validated[old_uid] = new_uid
    return validated


class TraceStore(_Sidecar):
    """Decaying signals over exact units. Each channel is an EWMA in [0, 1] of "this unit was hit", sampled
    once per logical tick; every accepted event is one tick and `advance()` adds idle ones. Nothing here changes
    a ranking: `trace_rerank` stays False until an ablation shows that it should."""

    FILENAME, SCHEMA = "traces.v1.json", "atlas.traces.v1"
    _SAVED = ("sources", "churn", "coaccess_edges", "conflict_trails", "agent_notes", "logical_tick", "wall_utc",
              "next_id")

    def __init__(self, generation: Generation, *, policy_digest: str = "", trace_rerank: bool = False):
        super().__init__(generation)
        self.policy_digest, self.trace_rerank = policy_digest, trace_rerank
        self._clear()

    def _clear(self) -> None:
        self.logical_tick, self.wall_utc, self.next_id = 0, "", 1
        self.sources: dict[str, list[Any]] = {}  # source_id -> [file sha256, extractor spec, occurrence]
        self.units: dict[tuple[Any, ...], list[Any]] = {}  # `endpoint_key` -> [*channels, tick]
        self.churn: dict[str, list[Any]] = {}  # source_id -> [value, tick]; outlives the units an edit retires
        self.coaccess_edges: dict[str, list[Any]] = {}  # "a\0b" -> [value, tick]
        self.conflict_trails, self.agent_notes = [], []
        self._events: deque[str] = deque(maxlen=MAX_EVENT_IDS)
        # Session -> the sources of this generation it opened, oldest first. Never saved. A flush empties the first; the
        # second is what a confirmation is checked against, and lasts as long as the generation.
        self._opened: dict[str, dict[str, None]] = {}
        self._verified: dict[str, dict[str, None]] = {}

    def advance(self, ticks: int = 1) -> None:
        """Let every signal evaporate by `ticks` samples without a hit."""
        _require(_count(ticks), "invalid_ticks")
        self.logical_tick += ticks
        self.wall_utc = max(self.wall_utc, datetime.now(timezone.utc).isoformat(timespec="seconds"))

    def _now(self, table: dict[Any, list[Any]], key: Any) -> list[float]:
        alphas = UNIT_ALPHAS if table is self.units else (ALPHA_SLOW,)
        *values, tick = table.get(key) or (*[0.0] * len(alphas), self.logical_tick)
        return [v * (1.0 - a) ** (self.logical_tick - tick) for v, a in zip(values, alphas)]

    def _hit(self, table: dict[Any, list[Any]], key: Any, gains: Sequence[float] = (ALPHA_SLOW,)) -> None:
        table[key] = [*(min(1.0, v + g) for v, g in zip(self._now(table, key), gains)), self.logical_tick]

    def _evict(self, table: dict[Any, list[Any]], cap: int, among: Iterable[Any] | None = None) -> None:
        """Drop the lowest-weight, then oldest, then smallest-key records of `among` until `cap` remain."""
        keys = list(table if among is None else among)
        if len(keys) > cap:
            for key in sorted(keys, key=lambda k: (sum(self._now(table, k)), table[k][-1], _order(k)))[:len(keys) - cap]:
                del table[key]

    def channels(self, key: Sequence[Any]) -> dict[str, float]:
        """Current channel values of one `(source_id, unit_id, occurrence, span_digest)`."""
        return dict(zip(("access_fast", "access_slow", "inhibit_fast", "churn"),
                        (*self._now(self.units, tuple(key)), *self._now(self.churn, key[0]))))

    def record(self, kind: str, units: Sequence[UnitRef | MediaRef], *, event_id: str, gen_cursor: str,
               summary: str = "", session: str = "", verified_opens: Iterable[str] | None = None, live: bool = False) -> dict[str, Any]:
        """Apply one event of the active generation and return its receipt; a repeated `event_id` is a no-op.
        `access` and `confirmed` raise the access channels, and `confirmed` also links the units' sources.
        A confirmation counts only for sources that `session` opened in this generation (`buffer_coaccess`), or that the
        caller vouches for in `verified_opens`. If any was not, the receipt says `unverified` and names it in `unopened`,
        nothing is reinforced, and the same event may be sent again once it was opened.
        `dead_end` raises inhibition. `note` and `conflict` store the summary; every conflict is a CANDIDATE.
        With `live`, only a record still kept that says the same of the same endpoints makes those two a duplicate, and is named.
        Any refusal is a ValueError with a machine-readable `reason`."""
        from .snapshot import is_withheld_path
        from .working_state import clean_annotation

        _require(gen_cursor == self.generation.cursor, "stale_generation")
        _require(kind in ("access", "confirmed", "dead_end", "note", "conflict"), "invalid_kind")
        _require(isinstance(event_id, str) and event_id, "invalid_event_id")
        refs = {endpoint_key(ref): ref for ref in (u if isinstance(u, MediaRef) else UnitRef(*u) for u in units)}
        _require((2 if kind == "conflict" else 1) <= len(refs) <= MAX_EVENT_UNITS, "invalid_unit_count")
        text, identities = clean_annotation(summary, "summary", MAX_SUMMARY_CHARS), {}
        while text != (text := clean_annotation(text, "summary", MAX_SUMMARY_CHARS)):
            pass  # a redaction can expose another; a stored summary is one that cleaning leaves unchanged
        _require(text or kind != "note", "invalid_summary", "a note needs a summary")
        for key, ref in refs.items():
            spec = getattr(ref, "extractor_spec_sha256", "")
            _require(_is_endpoint(key) and (len(key) == 5 or _hex(ref.file_sha256)) and (spec == "" or _hex(spec)), "invalid_unit")
            _require(not is_withheld_path(ref.source_id), "secret_refused")
            if len(key) == 5:
                continue  # `sources` and the edges between them know only what the text index knows
            identity = [ref.file_sha256, spec, ref.occurrence]
            known = identities.setdefault(ref.source_id, self.sources.get(ref.source_id, identity))
            _require(known == identity, "source_identity_mismatch")
        receipt = {"status": "duplicate", "kind": kind, "gen_cursor": gen_cursor, "record_id": None}
        if kind == "confirmed":
            opened = self.verified_opens(session) if verified_opens is None else frozenset(verified_opens)
            if unopened := sorted({key[0] for key in refs} - opened):
                return {**receipt, "status": "unverified", "unopened": unopened, "logical_tick": self.logical_tick}
        live, held = live and kind in ("note", "conflict"), self.agent_notes if kind == "note" else self.conflict_trails
        if live and (same := [r["id"] for r in held if r["summary"] == text and {*map(tuple, r["units"])} == refs.keys()]):
            return {**receipt, "record_id": same[-1], "logical_tick": self.logical_tick}
        event = hashlib.sha256(event_id.encode("utf-8", "surrogatepass")).hexdigest()[:32]  # never the caller's text
        if live or event not in self._events:
            self._events.extend(() if live else (event,))
            self.advance()
            self.sources.update(identities)
            receipt["status"] = "recorded"
            if kind in ("note", "conflict"):
                cap, tag = (MAX_NOTES, {"label": "agent_note"}) if kind == "note" else (MAX_CONFLICTS, {"channel": "CANDIDATE"})
                receipt["record_id"], self.next_id = f"{kind[0]}{self.next_id}", self.next_id + 1
                held.append({"id": receipt["record_id"], **tag, "summary": text, "units": [list(k) for k in refs],
                             "tick": self.logical_tick, "wall_utc": self.wall_utc, "origin_gen_cursor": gen_cursor})
                del held[:-cap]
            else:
                gains = (0.0, 0.0, ALPHA_FAST) if kind == "dead_end" else (ALPHA_FAST, ALPHA_SLOW, 0.0)
                for key in refs:
                    self._hit(self.units, key, gains)
                self._evict(self.units, MAX_UNITS)
            if kind == "confirmed":
                self._link(combinations(sorted(identities), 2))
            self._drop_unreferenced()
        return {**receipt, "logical_tick": self.logical_tick}

    def _link(self, pairs: Iterable[tuple[str, str]]) -> None:
        """Raise the edge of each sorted pair of sources once, then bring the table back under its caps."""
        edges, near = self.coaccess_edges, {}
        for a, b in pairs:
            self._hit(edges, f"{a}\0{b}")
            near[a], near[b] = [], []
        for key in edges:
            for sid in key.split("\0"):
                if sid in near:
                    near[sid].append(key)
        for sid in sorted(near):
            self._evict(edges, MAX_DEGREE, [k for k in near[sid] if k in edges])
        self._evict(edges, MAX_EDGES)

    def buffer_coaccess(self, gen: Generation, source_id: str, *, session: str = "") -> bool:
        """Remember, in memory only, that `session` opened this source. Call it for a verified `atlas_open` and never for
        a map result: being shown is not being used. False, and nothing is kept, when `gen` is not the active generation."""
        from .snapshot import is_withheld_path

        if gen != self.generation or not source_id or "\0" in source_id or is_withheld_path(source_id):
            return False
        for table, most in ((self._opened, MAX_EVENT_UNITS), (self._verified, MAX_VERIFIED_OPENS)):
            opened = table.pop(session, {})
            opened.pop(source_id, None)
            table[session] = opened
            opened[source_id] = None  # most recent last, in both dicts
            for held, cap in ((opened, most), (table, MAX_BUFFERED_SESSIONS)):
                if len(held) > cap:
                    del held[next(iter(held))]
        return True

    def verified_opens(self, session: str = "") -> frozenset[str]:
        """The sources `session` opened in the active generation, as far as they are remembered."""
        return frozenset(self._verified.get(session, ()))

    def flush_coaccess(self, gen: Generation, active_sources: Mapping[str, Mapping[str, Any]]) -> int:
        """Empty the buffer into the coaccess edges and return how many pairs were raised. `active_sources` is the source
        census of `gen`. Pairs form within one session, count once per flush, and need both sources active; everything
        buffered under another generation is discarded."""
        opened, self._opened = self._opened, {}
        if gen != self.generation:
            return 0
        pairs = sorted({pair for sids in opened.values() for pair in combinations(sorted(active_sources.keys() & sids), 2)})
        if pairs:
            self.advance()
            for sid in {s for pair in pairs for s in pair}:
                e = active_sources[sid]
                self.sources[sid] = [e["content_sha256"], e.get("extractor_spec_sha256", ""), e["occurrence_id"]]
            self._link(pairs)
            self._drop_unreferenced()
        return len(pairs)

    def _drop_unreferenced(self) -> None:
        held = {k[0] for k in self.units if len(k) == 4} | {s for k in self.coaccess_edges for s in k.split("\0")}
        held |= {u[0] for r in (*self.agent_notes, *self.conflict_trails) for u in r["units"] if len(u) == 4}
        self.sources = {s: v for s, v in self.sources.items() if s in held}

    def media_endpoints(self) -> list[Sequence[Any]]:
        """Every place in media that a record or a signal names."""
        cited = (u for r in (*self.agent_notes, *self.conflict_trails) for u in r["units"])
        return [k for k in (*self.units, *cited) if len(k) == 5]

    @classmethod
    def peek_policy_digest(cls, index_dir: str | Path, generation: Generation) -> str | None:
        """Return saved policy_digest if the sidecar is within cap, schema-matched, and bound to `generation`.

        Callers must still pass the returned digest into `TraceStore.load()` for full SHA-256 and
        structural verification before trusting any record.
        """
        path = Path(index_dir) / cls.FILENAME
        try:
            with open(path, "rb") as fh:
                raw = fh.read(MAX_SIDECAR_BYTES + 1)
            if len(raw) > MAX_SIDECAR_BYTES:
                return None
            doc = json.loads(raw)["payload"]
            if (doc.get("schema"), doc.get("generation")) != (cls.SCHEMA, list(generation)):
                return None
            pd = doc.get("policy_digest")
            return pd if isinstance(pd, str) else None
        except (OSError, ValueError, TypeError, LookupError, AttributeError, RecursionError):
            return None

    def on_corpus_delta(self, generation: Generation, census: Mapping[str, Mapping[str, Any]], *,
                        policy_digest: str | None = None, active_unit_ids: Iterable[int] | None = None,
                        media_alive: Callable[[Sequence[Any]], bool] = lambda key: False,
                        uid_remap: Mapping[int, int] | None = None,
                        verify_unit: Callable[[Sequence[Any], int], bool] | None = None,
                        uid_renumbered: bool = False) -> dict:
        """Rebind to `generation`, dropping every record its source census no longer vouches for.
        A record survives only while each source it names keeps its file hash, extractor spec and occurrence and,
        given `active_unit_ids`, while each unit is still active. For places in media only `media_alive` vouches.
        When numeric unit IDs were renumbered (e.g. full-row compaction), callers must pass an exact injective
        `uid_remap` (`old_uid -> new_uid`, with `-1` for retired) and ideally `verify_unit(old_key, new_uid)`
        checking exact native pointer location identity; with `uid_renumbered=True` and no `uid_remap`, all
        4-tuple passage endpoints fail closed and are reported as lost (never silently rebound by numeric UID).
        A new lineage, an older generation or a changed scan policy clears the whole store. The report names
        dropped records by id, never by content, and `affected_sources` maps each id to the sources whose change
        dropped it (after a reset, all it cited)."""
        generation.cursor  # raises before anything changes
        remap = _validate_uid_remap(uid_remap) if uid_remap is not None else None
        if active_unit_ids is not None and not isinstance(active_unit_ids, Set):
            active_unit_ids = set(map(int, active_unit_ids))  # an array or iterator is searched slowly, or only once
        old, notes, conflicts = self.generation, self.agent_notes, self.conflict_trails
        resolve = lambda k: None
        policy = self.policy_digest if policy_digest is None else policy_digest
        reset = ("lineage" if generation.lineage != old.lineage else "policy" if policy != self.policy_digest
                 else "history" if generation[1:3] < old[1:3] else None)
        self.generation, self.policy_digest = generation, policy
        if generation != old:
            self._opened, self._verified = {}, {}
        if reset:
            self._clear()
        else:
            live = {s for s, v in self.sources.items() if (e := census.get(s)) is not None and v == [
                e.get("content_sha256"), e.get("extractor_spec_sha256", ""), e.get("occurrence_id")]}

            def resolve(k: Sequence[Any]) -> tuple[Any, ...] | None:
                if len(k) == 5:
                    return tuple(k) if media_alive(k) else None
                if len(k) != 4 or k[0] not in live:
                    return None
                if remap is not None:
                    new_uid = remap.get(k[1])
                    if new_uid is None or new_uid < 0:
                        return None
                    if active_unit_ids is not None and new_uid not in active_unit_ids:
                        return None
                    if verify_unit is not None and not verify_unit(k, new_uid):
                        return None
                    return (k[0], new_uid, k[2], k[3])
                if uid_renumbered:
                    return None  # fail closed: never reuse old numeric UIDs after renumbering
                if active_unit_ids is not None and k[1] not in active_unit_ids:
                    return None
                return tuple(k)

            for sid in sorted(self.sources.keys() - live):
                self._hit(self.churn, sid)
            self.churn = {s: v for s, v in self.churn.items() if s in census}
            self._evict(self.churn, MAX_UNITS)
            new_units: dict[tuple[Any, ...], list[Any]] = {}
            for k, v in self.units.items():
                if (rk := resolve(k)) is not None:
                    new_units[rk] = v
            self.units = new_units
            self.coaccess_edges = {k: v for k, v in self.coaccess_edges.items() if live.issuperset(k.split("\0"))}

            def _rebind_records(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
                kept_records: list[dict[str, Any]] = []
                for r in records:
                    mapped = [resolve(u) for u in r["units"]]
                    if all(rk is not None for rk in mapped):
                        kept_records.append({**r, "units": [list(rk) for rk in mapped]})
                return kept_records

            self.agent_notes = _rebind_records(notes)
            self.conflict_trails = _rebind_records(conflicts)
            self._drop_unreferenced()
        kept = {r["id"] for r in (*self.agent_notes, *self.conflict_trails)}
        lost_notes, lost_conflicts = ([r for r in table if r["id"] not in kept] for table in (notes, conflicts))
        return {"reset": reset, "affected_notes": [r["id"] for r in lost_notes],
                "affected_conflicts": [r["id"] for r in lost_conflicts],
                "affected_sources": {r["id"]: sorted({u[0] for u in r["units"] if resolve(u) is None})
                                     for r in (*lost_notes, *lost_conflicts)}}

    def _doc(self) -> dict[str, Any]:
        return {**super()._doc(), "events": [*self._events], "units": [
            [*k, *v] for k, v in sorted(self.units.items(), key=lambda item: _order(item[0]))]}

    def _restore(self, doc: Mapping[str, Any]) -> None:
        from .snapshot import is_withheld_path
        from .working_state import clean_annotation

        tick, pairs = doc["logical_tick"], [*doc["churn"].values(), *doc["coaccess_edges"].values()]
        records = [*doc["agent_notes"], *doc["conflict_trails"]]
        named = {*doc["sources"], *doc["churn"], *(row[0] for row in doc["units"]),
                 *(s for k in doc["coaccess_edges"] for s in k.split("\0")), *(u[0] for r in records for u in r["units"])}
        _require(_count(tick) and all(map(_is_endpoint, (*(row[:-4] for row in doc["units"]), *(u for r in records for u in r["units"]))))
                 and all(parse_gen_cursor(r["origin_gen_cursor"]) for r in records if "origin_gen_cursor" in r)  # older ones have none
                 and all(len(v) == 2 for v in pairs) and all(type(v) is float and 0.0 <= v <= 1.0 and _count(_tick) and _tick <= tick
                         for *values, _tick in (*(row[-4:] for row in doc["units"]), *pairs) for v in values)
                 and all(r["label"] == "agent_note" for r in doc["agent_notes"])
                 and all(r["channel"] == "CANDIDATE" for r in doc["conflict_trails"])
                 and all(clean_annotation(r["summary"], "summary", MAX_SUMMARY_CHARS) == r["summary"] for r in records)
                 and not any(map(is_withheld_path, named)), "damaged")
        super()._restore(doc)
        self.units = {tuple(row[:-4]): row[-4:] for row in doc["units"]}
        self._events.extend(doc["events"])

    def _shed(self) -> None:
        for table in (self.units, self.coaccess_edges, self.churn):
            self._evict(table, len(table) * 7 // 8)
        if not self.units:
            del self.conflict_trails[:1], self.agent_notes[:1]
            for _ in range(len(self._events) + 7 >> 3):
                self._events.popleft()
        self._drop_unreferenced()


_STEP_DETAILS = ("changed_locators", "retired_ptr_ids", "current_ptr_ids")


def _known_items(given: Any, what: str) -> list[Any] | str:
    """A caller's locators or pointer ids for one source, or "unknown": a list too long to keep is not cut short."""
    if given is None or given == "unknown":
        return "unknown"
    _require(not isinstance(given, str), "invalid_" + what)
    items = [list(i) if isinstance(i, tuple) else i for i in given]
    for i in items:
        _require(_PTR_ID.fullmatch(i) if what != "changed_locators" and isinstance(i, str) else
                 what == "changed_locators" and (isinstance(i, str) and 0 < len(i) <= MAX_SUMMARY_CHARS or isinstance(i, list)
                                                 and len(i) == 2 and all(map(_count, i)) and i[0] <= i[1]), "invalid_" + what)
    return [i for n, i in enumerate(items) if i not in items[:n]] if len(items) <= MAX_LOCATORS else "unknown"


def _own_locators(modified: Iterable[Mapping[str, Any]], given: Mapping[str, Any]) -> list[dict[str, Any]]:
    return [{"source_id": s, "locators": _known_items(given[s], "changed_locators") if s in given else copy.copy(
        m["changed_line_intervals"])} for m in modified for s in [m["source_id"]]]


class ChangeJournal(_Sidecar):
    """The last `MAX_TRANSITIONS` committed steps, each in the coordinates of the generation it produced.
    Where generations were committed unseen, or a step was too large to save, a `gap` entry replaces everything before
    it: no query crosses it.

    Every step a query returns says where each modified source changed (`changed_locators`: line ranges `[first, last]` or
    locators such as `pdf:page=3`) and which pointer ids it retired and made current. Each is "unknown" unless known."""
    FILENAME, SCHEMA, _SAVED = "journal.v1.json", "atlas.journal.v1", ("transitions",)

    def __init__(self, generation: Generation):
        super().__init__(generation)
        self.transitions: list[dict[str, Any]] = []

    def record_gap(self, to: Generation) -> None:
        """Forget the history before `to`: what led to it was not seen, so no difference from it can be vouched for."""
        self.transitions = [{"from_cursor": self.generation.cursor, "to_cursor": to.cursor, "gap": True}]
        self.generation = to

    def record_transition(self, to: Generation, before: Mapping[str, Any], after: Mapping[str, Any],
                          affected: Mapping[str, Any] | None = None, *, changed_locators: Mapping[str, Any] | None = None,
                          retired_ptr_ids: Mapping[str, Any] | None = None,
                          current_ptr_ids: Mapping[str, Any] | None = None) -> None:
        """Append the step from the journal's generation (source census `before`) to `to` (census `after`), with the
        record ids a `TraceStore.on_corpus_delta` report says it dropped.
        One commit raises `data_version` by exactly one. A larger jump, a new lineage or an older generation means
        that commits were missed, and is recorded as a gap.
        The last three map a source to what the caller knows of it. Without `changed_locators` the exact line intervals
        of the census are used. A source that did not change is ignored."""
        from .snapshot import census_delta

        was = self.generation
        if to == was:
            return
        delta = census_delta(before, after)
        successor = to.data_version == was.data_version + 1 and to.epoch_id - was.epoch_id in (0, 1)
        rewritten = to[1:3] == was[1:3] and not any(delta.values())  # the same contents, saved again
        if to.lineage != was.lineage or not (successor or rewritten):
            return self.record_gap(to)
        lost = {k: v for k, v in (affected or {}).items() if k != "reset" and v}
        changed = [m["source_id"] for m in delta["modified"]]
        details = {"changed_locators": _own_locators(delta["modified"], changed_locators or {})}
        for name, given, sids in (("retired_ptr_ids", retired_ptr_ids, sorted([*changed, *delta["removed"]])),
                                  ("current_ptr_ids", current_ptr_ids, sorted([*changed, *delta["added"]]))):
            details[name] = "unknown" if given is None else [
                {"source_id": s, "ptr_ids": _known_items(given.get(s), name)} for s in sids]
        step = {"from_cursor": was.cursor, "to_cursor": to.cursor, **delta, **lost, **details}
        kept = [*self.transitions, step]
        self.transitions, self.generation = kept[-MAX_TRANSITIONS:], to

    def query_since(self, since_cursor: str = "", paths: Iterable[str] | None = None) -> dict[str, Any]:
        """Every retained step after `since_cursor` (default: all of them) and one net `summary`, optionally only
        for `paths` (files or directories; `.` is the whole corpus). A record id is kept when a source that
        retired it is. A cursor the history does not reach is `history_unavailable`, and so is a history that
        holds nothing but a gap."""
        known = [t for t in self.transitions if not t.get("gap")]
        cursors = [*(t["from_cursor"] for t in known), self.generation.cursor]
        found = since_cursor in cursors if since_cursor else bool(known) or not self.transitions
        wanted = [posixpath.normpath(p.replace("\\", "/").strip("/")) for p in paths or ()]  # "" becomes "."
        first = cursors.index(since_cursor) if since_cursor and found else 0
        steps, seen = copy.deepcopy(known[first:]) if found else [], {}
        name = lambda item: item["source_id"] if isinstance(item, dict) else item
        keep = lambda sid: not wanted or "." in wanted or any(sid == p or sid.startswith(p + "/") for p in wanted)
        for step in steps:  # one saved before these were recorded still says what its intervals do
            for kind, default in zip(_STEP_DETAILS, (_own_locators(step["modified"], {}), "unknown", "unknown")):
                held = step.setdefault(kind, default)
                step[kind] = held if held == "unknown" else [item for item in held if keep(name(item))]
        for step, kind in product(steps, ("added", "modified", "removed")):
            step[kind] = [item for item in step[kind] if keep(name(item))]
            for item in step[kind]:
                seen.setdefault(name(item), []).append((kind, item))
        for step in steps:
            causes = step.pop("affected_sources", {})
            for kind in step.keys() & {"affected_notes", "affected_conflicts"}:
                step[kind] = [i for i in step[kind] if i not in causes or any(map(keep, causes[i]))]
        net: dict[str, list[Any]] = {"added": [], "modified": [], "removed": []}
        for sid, events in sorted(seen.items()):
            existed, exists = events[0][0] != "added", events[-1][0] != "removed"
            if existed and exists:  # one step's intervals are never passed off as a cumulative diff
                net["modified"].append(dict(events[0][1]) if len(events) == 1 else {
                    "source_id": sid, "delta_status": "unknown", "changed_line_intervals": "unknown"})
            elif existed or exists:
                net["added" if exists else "removed"].append(sid)
        return {"from_cursor": cursors[first] if found else None, "to_cursor": self.generation.cursor,
                "history_status": "ok" if found else "history_unavailable", "transitions": steps,
                "summary": net if found else None}

    def _shed(self) -> None:
        if len(self.transitions) == 1 and self.transitions[0].keys() & set(_STEP_DETAILS):  # what changed outlives where
            self.transitions = [{k: v for k, v in self.transitions[0].items() if k not in _STEP_DETAILS}]
        elif len(self.transitions) == 1:  # even the bare step is too large: say that something is missing, not nothing
            self.transitions = [{**{k: self.transitions[0][k] for k in ("from_cursor", "to_cursor")}, "gap": True}]
        else:
            del self.transitions[:1]
