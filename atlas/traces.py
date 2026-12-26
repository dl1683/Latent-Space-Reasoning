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
from typing import Any, Iterable, Mapping, NamedTuple, Sequence

MAX_UNITS, MAX_EDGES, MAX_DEGREE, MAX_CONFLICTS, MAX_NOTES, MAX_EVENT_IDS = 8192, 4096, 8, 256, 128, 1024
MAX_EVENT_UNITS, MAX_SUMMARY_CHARS, MAX_TRANSITIONS, MAX_SIDECAR_BYTES = 20, 300, 64, 5 * 1024 * 1024 - 1
ALPHA_FAST, ALPHA_SLOW = 0.2, 0.02
UNIT_ALPHAS = (ALPHA_FAST, ALPHA_SLOW, ALPHA_FAST)  # access_fast, access_slow, inhibit_fast
_HEX64 = re.compile(r"[0-9a-f]{64}")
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


class _Sidecar:
    """Persistence shared by both files: full generation, payload digest, size cap, atomic replace."""
    FILENAME, SCHEMA, _SAVED, policy_digest = "", "", (), ""

    def __init__(self, generation: Generation):
        generation.cursor  # raises for an uncommitted generation
        self.generation, self.load_status = generation, "new"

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
            store.load_status = "ok"
        except (OSError, ValueError, TypeError, LookupError, AttributeError, RecursionError) as exc:
            store = cls(generation, **options)  # nothing half-restored survives
            store.load_status = ("missing" if isinstance(exc, FileNotFoundError)
                                 else exc.reason if isinstance(exc, TraceError) else "damaged")
        return store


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
        self.units: dict[tuple[str, int, int, str], list[Any]] = {}  # -> [*channels, tick]
        self.churn: dict[str, list[Any]] = {}  # source_id -> [value, tick]; outlives the units an edit retires
        self.coaccess_edges: dict[str, list[Any]] = {}  # "a\0b" -> [value, tick]
        self.conflict_trails, self.agent_notes = [], []
        self._events: deque[str] = deque(maxlen=MAX_EVENT_IDS)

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
            for key in sorted(keys, key=lambda k: (sum(self._now(table, k)), table[k][-1], k))[:len(keys) - cap]:
                del table[key]

    def channels(self, key: Sequence[Any]) -> dict[str, float]:
        """Current channel values of one `(source_id, unit_id, occurrence, span_digest)`."""
        return dict(zip(("access_fast", "access_slow", "inhibit_fast", "churn"),
                        (*self._now(self.units, tuple(key)), *self._now(self.churn, key[0]))))

    def record(self, kind: str, units: Sequence[UnitRef], *, event_id: str, gen_cursor: str,
               summary: str = "") -> dict[str, Any]:
        """Apply one event of the active generation and return its receipt; a repeated `event_id` is a no-op.
        `access` and `confirmed` raise the access channels, and `confirmed` also links the units' sources.
        `dead_end` raises inhibition. `note` and `conflict` store the summary; every conflict is a CANDIDATE.
        Any refusal is a ValueError with a machine-readable `reason`."""
        from .snapshot import is_withheld_path
        from .working_state import clean_annotation

        _require(gen_cursor == self.generation.cursor, "stale_generation")
        _require(kind in ("access", "confirmed", "dead_end", "note", "conflict"), "invalid_kind")
        _require(isinstance(event_id, str) and event_id, "invalid_event_id")
        refs = {ref[:4]: ref for ref in (UnitRef(*u) for u in units)}
        _require((2 if kind == "conflict" else 1) <= len(refs) <= MAX_EVENT_UNITS, "invalid_unit_count")
        text, identities = clean_annotation(summary, "summary", MAX_SUMMARY_CHARS), {}
        while text != (text := clean_annotation(text, "summary", MAX_SUMMARY_CHARS)):
            pass  # a redaction can expose another; a stored summary is one that cleaning leaves unchanged
        _require(text or kind != "note", "invalid_summary", "a note needs a summary")
        for ref in refs.values():
            spec = ref.extractor_spec_sha256
            _require(isinstance(ref.source_id, str) and ref.source_id and "\0" not in ref.source_id
                     and _count(ref.unit_id) and _count(ref.occurrence) and _hex(ref.span_digest)
                     and _hex(ref.file_sha256) and (spec == "" or _hex(spec)), "invalid_unit")
            _require(not is_withheld_path(ref.source_id), "secret_refused")
            identity = [ref.file_sha256, spec, ref.occurrence]
            known = identities.setdefault(ref.source_id, self.sources.get(ref.source_id, identity))
            _require(known == identity, "source_identity_mismatch")
        receipt = {"status": "duplicate", "kind": kind, "gen_cursor": gen_cursor, "record_id": None}
        event = hashlib.sha256(event_id.encode("utf-8", "surrogatepass")).hexdigest()[:32]  # never the caller's text
        if event not in self._events:
            self._events.append(event)
            self.advance()
            self.sources.update(identities)
            receipt["status"], edges = "recorded", self.coaccess_edges
            if kind in ("note", "conflict"):
                table, cap, tag = ((self.agent_notes, MAX_NOTES, {"label": "agent_note"}) if kind == "note" else
                                   (self.conflict_trails, MAX_CONFLICTS, {"channel": "CANDIDATE"}))
                receipt["record_id"], self.next_id = f"{kind[0]}{self.next_id}", self.next_id + 1
                table.append({"id": receipt["record_id"], **tag, "summary": text, "units": [list(k) for k in refs],
                              "tick": self.logical_tick, "wall_utc": self.wall_utc})
                del table[:-cap]
            else:
                gains = (0.0, 0.0, ALPHA_FAST) if kind == "dead_end" else (ALPHA_FAST, ALPHA_SLOW, 0.0)
                for key in refs:
                    self._hit(self.units, key, gains)
                self._evict(self.units, MAX_UNITS)
            if kind == "confirmed":
                for a, b in combinations(sorted(identities), 2):
                    self._hit(edges, f"{a}\0{b}")
                for sid in sorted(identities):
                    self._evict(edges, MAX_DEGREE, [k for k in edges if sid in k.split("\0")])
                self._evict(edges, MAX_EDGES)
            self._drop_unreferenced()
        return {**receipt, "logical_tick": self.logical_tick}

    def _drop_unreferenced(self) -> None:
        held = {k[0] for k in self.units} | {s for k in self.coaccess_edges for s in k.split("\0")}
        held |= {u[0] for r in (*self.agent_notes, *self.conflict_trails) for u in r["units"]}
        self.sources = {s: v for s, v in self.sources.items() if s in held}

    def on_corpus_delta(self, generation: Generation, census: Mapping[str, Mapping[str, Any]], *,
                        policy_digest: str | None = None, active_unit_ids: Iterable[int] | None = None) -> dict:
        """Rebind to `generation`, dropping every record its source census no longer vouches for.
        A record survives only while each source it names keeps its file hash, extractor spec and occurrence and,
        given `active_unit_ids`, while each unit is still active. A new lineage, an older generation or a changed
        scan policy clears the whole store. The report names dropped records by id, never by content, and
        `affected_sources` maps each id to the sources whose change dropped it (after a reset, all it cited)."""
        generation.cursor  # raises before anything changes
        if active_unit_ids is not None and not isinstance(active_unit_ids, Set):
            active_unit_ids = set(map(int, active_unit_ids))  # an array or iterator is searched slowly, or only once
        old, notes, conflicts = self.generation, self.agent_notes, self.conflict_trails
        alive = lambda k: False
        policy = self.policy_digest if policy_digest is None else policy_digest
        reset = ("lineage" if generation.lineage != old.lineage else "policy" if policy != self.policy_digest
                 else "history" if generation[1:3] < old[1:3] else None)
        self.generation, self.policy_digest = generation, policy
        if reset:
            self._clear()
        else:
            live = {s for s, v in self.sources.items() if (e := census.get(s)) is not None and v == [
                e.get("content_sha256"), e.get("extractor_spec_sha256", ""), e.get("occurrence_id")]}
            alive = lambda k: k[0] in live and (active_unit_ids is None or k[1] in active_unit_ids)
            for sid in sorted(self.sources.keys() - live):
                self._hit(self.churn, sid)
            self.churn = {s: v for s, v in self.churn.items() if s in census}
            self._evict(self.churn, MAX_UNITS)
            self.units = {k: v for k, v in self.units.items() if alive(k)}
            self.coaccess_edges = {k: v for k, v in self.coaccess_edges.items() if live.issuperset(k.split("\0"))}
            self.agent_notes = [r for r in notes if all(map(alive, r["units"]))]
            self.conflict_trails = [r for r in conflicts if all(map(alive, r["units"]))]
            self._drop_unreferenced()
        kept = {r["id"] for r in (*self.agent_notes, *self.conflict_trails)}
        lost_notes, lost_conflicts = ([r for r in table if r["id"] not in kept] for table in (notes, conflicts))
        return {"reset": reset, "affected_notes": [r["id"] for r in lost_notes],
                "affected_conflicts": [r["id"] for r in lost_conflicts],
                "affected_sources": {r["id"]: sorted({u[0] for u in r["units"] if not alive(u)})
                                     for r in (*lost_notes, *lost_conflicts)}}

    def _doc(self) -> dict[str, Any]:
        return {**super()._doc(), "events": [*self._events], "units": [[*k, *v] for k, v in sorted(self.units.items())]}

    def _restore(self, doc: Mapping[str, Any]) -> None:
        from .snapshot import is_withheld_path
        from .working_state import clean_annotation

        tick, pairs = doc["logical_tick"], [*doc["churn"].values(), *doc["coaccess_edges"].values()]
        records = [*doc["agent_notes"], *doc["conflict_trails"]]
        named = {*doc["sources"], *doc["churn"], *(row[0] for row in doc["units"]),
                 *(s for k in doc["coaccess_edges"] for s in k.split("\0")), *(u[0] for r in records for u in r["units"])}
        _require(_count(tick) and all(len(row) == 8 for row in doc["units"]) and all(len(v) == 2 for v in pairs)
                 and all(type(v) is float and 0.0 <= v <= 1.0 and _count(_tick) and _tick <= tick
                         for *values, _tick in (*(row[4:] for row in doc["units"]), *pairs) for v in values)
                 and all(r["label"] == "agent_note" for r in doc["agent_notes"])
                 and all(r["channel"] == "CANDIDATE" for r in doc["conflict_trails"])
                 and all(clean_annotation(r["summary"], "summary", MAX_SUMMARY_CHARS) == r["summary"] for r in records)
                 and not any(map(is_withheld_path, named)), "damaged")
        super()._restore(doc)
        self.units = {tuple(row[:4]): row[4:] for row in doc["units"]}
        self._events.extend(doc["events"])

    def _shed(self) -> None:
        for table in (self.units, self.coaccess_edges, self.churn):
            self._evict(table, len(table) * 7 // 8)
        if not self.units:
            del self.conflict_trails[:1], self.agent_notes[:1]
            for _ in range(len(self._events) + 7 >> 3):
                self._events.popleft()
        self._drop_unreferenced()


class ChangeJournal(_Sidecar):
    """The last `MAX_TRANSITIONS` committed steps, each in the coordinates of the generation it produced.
    Where generations were committed unseen, a `gap` entry replaces everything before it: no query crosses it."""
    FILENAME, SCHEMA, _SAVED = "journal.v1.json", "atlas.journal.v1", ("transitions",)

    def __init__(self, generation: Generation):
        super().__init__(generation)
        self.transitions: list[dict[str, Any]] = []

    def record_gap(self, to: Generation) -> None:
        """Forget the history before `to`: what led to it was not seen, so no difference from it can be vouched for."""
        self.transitions = [{"from_cursor": self.generation.cursor, "to_cursor": to.cursor, "gap": True}]
        self.generation = to

    def record_transition(self, to: Generation, before: Mapping[str, Any], after: Mapping[str, Any],
                          affected: Mapping[str, Any] | None = None) -> None:
        """Append the step from the journal's generation (source census `before`) to `to` (census `after`), with the
        record ids a `TraceStore.on_corpus_delta` report says it dropped.
        One commit raises `data_version` by exactly one. A larger jump, a new lineage or an older generation means
        that commits were missed, and is recorded as a gap."""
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
        step = {"from_cursor": was.cursor, "to_cursor": to.cursor, **delta, **lost}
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
        del self.transitions[:1]
