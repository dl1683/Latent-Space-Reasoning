"""Host-side bridge from exact source reads to core Atlas impact orientation."""
from __future__ import annotations

from collections.abc import Mapping
from hashlib import sha256
import re
import threading
from typing import Any, Callable, Sequence

MAX_FORWARDED_RECEIPTS = 16  # the bounded `opened` view forwarded to Atlas.orient (MCP maxItems)
_RECEIPT_FIELDS = ("source_id", "byte_start", "byte_end", "sha256", "epoch_id", "data_version")
# Complete derived (PDF / DOCX) receipt identity: never collapsed onto a raw key.
_DERIVED_RECEIPT_FIELDS = (
    "source_id", "file_sha256", "extractor_spec_sha256", "locator", "utf8_start", "utf8_end",
    "derived_span_sha256", "epoch_id", "data_version",
)
# The ONE canonical JSON receipt shape (CLI `--opened-json` and MCP `opened` share it).
RAW_RECEIPT_KEYS = frozenset(_RECEIPT_FIELDS)
RAW_RECEIPT_OPTIONAL = frozenset({
    "chunk_sha256s", "snapshot_lineage_id", "loaded_manifest_sha256", "generation_instance_id"})
DERIVED_RECEIPT_KEYS = frozenset(_DERIVED_RECEIPT_FIELDS)
DERIVED_RECEIPT_OPTIONAL = frozenset({
    "unit_id", "kind", "snapshot_lineage_id", "loaded_manifest_sha256", "generation_instance_id"})
RAW_RECEIPT_ONLY_KEYS = (RAW_RECEIPT_KEYS - DERIVED_RECEIPT_KEYS) | {"chunk_sha256s"}
DERIVED_ONLY_KEYS = DERIVED_RECEIPT_KEYS - RAW_RECEIPT_KEYS
_LOCATOR_RE = re.compile(r"(pdf:page|docx:para)=(0|[1-9][0-9]*)")  # used with fullmatch: no \n slack
_HEX = frozenset("0123456789abcdef")


def is_hex64(value: Any) -> bool:
    return isinstance(value, str) and len(value) == 64 and all(c in _HEX for c in value)


def receipt_generation(fields: Mapping[str, Any]) -> str | None:
    """Validated optional `generation_instance_id` of a receipt mapping (None = key absent).

    It names one unpublished in-memory generation and only ever accompanies the lineage + manifest binding."""
    if "generation_instance_id" not in fields:
        return None
    generation = fields["generation_instance_id"]
    if not isinstance(generation, str) or not generation:
        raise ValueError("receipt generation_instance_id must be a non-empty string")
    if "snapshot_lineage_id" not in fields or "loaded_manifest_sha256" not in fields:
        raise ValueError("receipt generation_instance_id requires both lineage and loaded manifest identity")
    return generation


def is_derived_receipt_mapping(item: Any) -> bool:
    """True when a receipt mapping claims the derived variant (any derived-only key or kind="derived")."""
    return isinstance(item, Mapping) and bool(item.keys() & DERIVED_ONLY_KEYS or item.get("kind") == "derived")


def normalize_json_opened_receipts(
    opened: Any,
    *,
    max_items: int | None = None,
    coerce_whole_floats: bool = False,
    allow_null_unit_id: bool = False,
) -> list[dict[str, Any]]:
    """Fail-closed (`ValueError`) validation of a JSON `opened` array into defensive receipt copies.

    Raw: exactly `RAW_RECEIPT_KEYS` + optional `chunk_sha256s`. Derived: exactly `DERIVED_RECEIPT_KEYS`
    + optional `unit_id` / `kind="derived"`. Mixed, partial or extra-key receipts are refused. With
    `coerce_whole_floats` (JSON-RPC clients may send `3.0`), whole floats become ints; bools never do."""
    if not isinstance(opened, list) or (max_items is not None and len(opened) > max_items):
        raise ValueError("opened must be a bounded JSON array of receipts")

    def strict_int(r: dict[str, Any], key: str, minimum: int) -> None:
        v = r[key]
        if coerce_whole_floats and type(v) is float and v.is_integer():
            v = r[key] = int(v)
        if type(v) is not int or v < minimum:
            raise ValueError(f"receipt {key} must be an integer >= {minimum}")

    out = []
    for item in opened:
        if not isinstance(item, dict):
            raise ValueError("each opened receipt must be a JSON object")
        derived = is_derived_receipt_mapping(item)
        required, optional = ((DERIVED_RECEIPT_KEYS, DERIVED_RECEIPT_OPTIONAL) if derived
                              else (RAW_RECEIPT_KEYS, RAW_RECEIPT_OPTIONAL))
        keys = item.keys()
        if (derived and keys & RAW_RECEIPT_ONLY_KEYS) or not required <= keys or keys - required - optional:
            raise ValueError("opened receipt has mixed, missing or unexpected fields")
        r = dict(item)
        if not isinstance(r["source_id"], str) or not r["source_id"].strip():
            raise ValueError("receipt source_id must be a non-empty string")
        start, end = ("utf8_start", "utf8_end") if derived else ("byte_start", "byte_end")
        int_keys = [start, "epoch_id", "data_version"]
        if "unit_id" in r and not (allow_null_unit_id and r["unit_id"] is None):
            int_keys.append("unit_id")
        for key in int_keys:
            strict_int(r, key, 0)
        strict_int(r, end, r[start] + 1)
        if derived:
            digests = [r["file_sha256"], r["extractor_spec_sha256"], r["derived_span_sha256"]]
            loc_match = _LOCATOR_RE.fullmatch(r["locator"]) if isinstance(r["locator"], str) else None
            if r.get("kind", "derived") != "derived" or loc_match is None:
                raise ValueError("derived receipt needs kind='derived' and a canonical locator")
            int(loc_match.group(2))  # enforce Python int string-digit limit parity with extract.parse_locator
        else:
            chunks = r.get("chunk_sha256s", [])
            if not isinstance(chunks, list) or ("chunk_sha256s" in r and not chunks):
                raise ValueError("chunk_sha256s must be a non-empty list of digests")
            if "chunk_sha256s" in r:
                r["chunk_sha256s"] = list(chunks)
            digests = [r["sha256"], *chunks]
        if not all(is_hex64(h) for h in digests):
            raise ValueError("receipt digests must be 64-char lowercase hex")
        generation = receipt_generation(r)
        has_lineage = "snapshot_lineage_id" in r
        has_manifest = "loaded_manifest_sha256" in r
        if has_lineage != has_manifest:
            raise ValueError("snapshot receipt binding must include both lineage and loaded manifest identity")
        if has_lineage:
            if not isinstance(r["snapshot_lineage_id"], str):
                raise ValueError("receipt snapshot_lineage_id must be a string")
            if r["loaded_manifest_sha256"] != "" and not is_hex64(r["loaded_manifest_sha256"]):
                raise ValueError("receipt loaded_manifest_sha256 must be empty or a lowercase SHA-256 digest")
            if not r["snapshot_lineage_id"] and not r["loaded_manifest_sha256"] and generation is None:
                raise ValueError("receipt snapshot binding cannot have all identities empty")
        out.append(r)
    return out


def _is_derived(obj: Any) -> bool:
    return (obj.get("kind") == "derived" or "locator" in obj) if isinstance(obj, dict) else (
        getattr(obj, "kind", "raw") == "derived")


def receipt_key(obj: Any) -> tuple[Any, ...]:
    """Variant-complete identity of a pointer or receipt (raw / derived keys never collide)."""
    fields = _DERIVED_RECEIPT_FIELDS if _is_derived(obj) else _RECEIPT_FIELDS
    if isinstance(obj, dict):
        return ("derived" if fields is _DERIVED_RECEIPT_FIELDS else "raw", *(obj[k] for k in fields))
    return ("derived" if fields is _DERIVED_RECEIPT_FIELDS else "raw", *(getattr(obj, k) for k in fields))


def _receipt_binding(obj: Any) -> tuple[tuple[str, Any], ...]:
    """The (key, value) snapshot identities a receipt names; empty for an unbound (legacy) receipt.

    A mapping key explicitly set to None is still named, so it never matches a verified row; on
    receipt objects a None attribute is the absent default."""
    keys = ("snapshot_lineage_id", "loaded_manifest_sha256", "generation_instance_id")
    if isinstance(obj, Mapping):
        return tuple((k, obj[k]) for k in keys if k in obj)
    return tuple((k, v) for k in keys if (v := getattr(obj, k, None)) is not None)


def bounded_receipts(
    receipts: Sequence[Any], follow_index: int | None = None, *, limit: int = MAX_FORWARDED_RECEIPTS,
) -> tuple[list[Any], int | None]:
    """The ONE bounded receipt view: `(forwarded, follow_id)`.

    `forwarded` holds at most `limit` receipts in read order: the newest ones, with the receipt at
    `follow_index` (an index into the FULL `receipts` list) always kept, replacing the oldest of
    them when needed. `follow_id` is that receipt's zero-based index inside `forwarded`."""
    if type(limit) is not int or limit < 1:
        raise ValueError("receipt view limit must be a positive integer")
    n = len(receipts)
    if follow_index is not None and (type(follow_index) is not int or not 0 <= follow_index < n):
        raise ValueError("follow_id index outside the verified session receipts")
    start = max(0, n - limit)
    window = list(range(start, n))
    if follow_index is not None and follow_index < start:
        window = [follow_index, *range(n - limit + 1, n)]
    return [receipts[i] for i in window], (None if follow_index is None else window.index(follow_index))


class StaleCoreGeneration(RuntimeError):
    """The Atlas pin changed (or is disk-commit fenced) after the orientation that started this session."""


class CoreReadSession:
    """Bind exact pointer reads to one core Atlas orientation generation.

    Exactly one reader: `fetch_range(source_id, source_version, byte_start, byte_end)` must return
    those exact raw bytes (raw pointers only); `verified_reader(pointer)` receives the pinned pointer
    itself (raw OR derived) and must return its custody-verified span bytes (a derived reader
    re-derives the span from the container: `extract.verify_derived_span` /
    `_verify_admitted_pdf_span`). The session re-checks every returned span's length and digest. Only
    pointers returned by the initial or subsequent session orientations may be opened. All turns
    share the same pin, receipts, and read budget. `atlas.head_state()` must return the published pin
    and its disk-commit fence atomically: a fenced head never starts a session, releases bytes or
    yields receipts, and the orientation's manifest identity must match the pinned head.
    """

    def __init__(
        self,
        atlas: Any,
        orientation: Any,
        fetch_range: Callable[[str, str, int, int], bytes] | None = None,
        *,
        verified_reader: Callable[[Any], bytes] | None = None,
        calls: int = 8,
        max_bytes: int = 4096,
    ) -> None:
        if (fetch_range is None) == (verified_reader is None):
            raise ValueError("pass exactly one of fetch_range or verified_reader")
        if not callable(fetch_range if verified_reader is None else verified_reader):
            raise ValueError("fetch_range must be callable" if verified_reader is None
                             else "verified_reader must be callable")
        if type(calls) is not int or calls < 0 or type(max_bytes) is not int or max_bytes < 0:
            raise ValueError("read call and byte budgets must be nonnegative integers")
        if not hasattr(orientation, "epoch_id") or not hasattr(orientation, "data_version"):
            raise ValueError("orientation must be a core Atlas OrientationResult")
        if not callable(getattr(atlas, "head_state", None)):
            raise ValueError("atlas must expose an atomic head_state() -> (pin, fenced)")

        self._atlas = atlas
        self.epoch_id = int(orientation.epoch_id)
        self.data_version = int(orientation.data_version)
        self._pin = self._unfenced_head()
        state = self._pin.payload
        if (state.epoch_id, state.data_version) != (self.epoch_id, self.data_version):
            raise StaleCoreGeneration("orientation result no longer matches the active Atlas generation")
        if str(getattr(orientation, "loaded_manifest_sha256", "")) != str(
                getattr(state, "loaded_manifest_sha256", "")):
            raise StaleCoreGeneration("orientation manifest does not match the pinned Atlas generation")
        self._generation_instance_id = str(getattr(state, "receipt_generation_id", ""))
        if str(getattr(orientation, "generation_instance_id", "")) != self._generation_instance_id:
            raise StaleCoreGeneration("orientation does not match the pinned in-memory generation")
        self._snapshot_lineage_id = str(getattr(state, "snapshot_lineage_id", ""))
        self._loaded_manifest_sha256 = str(getattr(state, "loaded_manifest_sha256", ""))
        self._fetch_range = fetch_range
        self._verified_reader = verified_reader
        self._max_calls = calls
        self._max_bytes = max_bytes
        self._spent = 0
        self._calls = 0
        self._attempted_calls = 0  # monotonic: every reserved read, never refunded (see attempted_calls)
        self._attempted_bytes = 0
        self._opened: list[dict[str, Any]] = []
        self._pointers: dict[int, Any] = {}
        self._read_units: dict[int, int] = {}  # unit_id -> index of its verified receipt in _opened
        self._reading_units: set[int] = set()
        self._lock = threading.Lock()

        self._register_orientation(orientation)

    def _register_orientation(self, orientation: Any) -> None:
        """Validate a complete result before extending the session's offer set."""
        self._require_current()
        if (orientation.epoch_id, orientation.data_version) != (self.epoch_id, self.data_version):
            raise StaleCoreGeneration("orientation result no longer matches the active Atlas generation")
        state = self._pin.payload
        offered = {}
        for pointer in orientation.pointers:
            unit_id = int(pointer.unit_id)
            if unit_id not in state.active_set:
                raise StaleCoreGeneration("orientation returned a pointer outside its active Atlas pin")
            pinned_pointer = state.pointers[unit_id]
            if pointer != pinned_pointer:
                raise StaleCoreGeneration("orientation pointer differs from the pinned Atlas unit")
            if unit_id in offered:
                raise ValueError("orientation contains a duplicate pointer unit")
            offered[unit_id] = pinned_pointer
        with self._lock:
            self._require_current()
            self._pointers.update(offered)

    def _unfenced_head(self) -> Any:
        """The published pin, sampled atomically with its disk-commit fence (fenced -> stale)."""
        head, fenced = self._atlas.head_state()
        if fenced:
            raise StaleCoreGeneration("Atlas publication is fenced by an unresolved disk commit")
        return head

    def _require_current(self) -> None:
        if self._unfenced_head() is not self._pin:
            raise StaleCoreGeneration("Atlas generation changed during the read session")
        state = self._pin.payload
        if (str(getattr(state, "snapshot_lineage_id", "")) != self._snapshot_lineage_id
                or str(getattr(state, "loaded_manifest_sha256", "")) != self._loaded_manifest_sha256):
            raise StaleCoreGeneration("Atlas snapshot identity changed during the read session")

    @property
    def core_opened(self) -> list[dict[str, Any]]:
        """Defensive copies of verified receipts for Atlas.orient(opened=...)."""
        with self._lock:
            self._require_current()
            return [dict(row, chunk_sha256s=list(row["chunk_sha256s"])) if "chunk_sha256s" in row else dict(row)
                    for row in self._opened]

    def _offered_unit(self, obj: Any) -> int | None:
        """unit_id when `obj` is exactly a pointer this session offered, else None.

        An unchanged unit keeps its first-observed `data_version` after an incremental maintain,
        while its receipt is bound to the session generation; an offered pointer therefore resolves
        by unit identity (span custody already matched the pin). Receipt mappings stay exact."""
        if isinstance(obj, Mapping):
            return None
        uid = getattr(obj, "unit_id", None)
        return uid if type(uid) is int and uid in self._pointers and self._pointers[uid] == obj else None

    def receipt_index(self, pointer_or_receipt: Any) -> int | None:
        """Index of a verified receipt in the full session receipt list (None = never read)."""
        with self._lock:
            self._require_current()
            uid = self._offered_unit(pointer_or_receipt)
            if uid is not None:
                return self._read_units.get(uid)
            values = receipt_key(pointer_or_receipt)
            binding = _receipt_binding(pointer_or_receipt)
            return next((i for i, row in enumerate(self._opened) if receipt_key(row) == values
                         and (not binding or binding == _receipt_binding(row))), None)

    def forwarded_receipts(self, follow_id: Any = None) -> tuple[list[dict[str, Any]], int | None]:
        """Bounded `opened` view (see `bounded_receipts`) and the follow_id rebased onto it.

        An integer `follow_id` indexes the full session receipt list. Any other selector (sha256,
        source_id, tuple, mapping, Pointer) is resolved against the FULL verified receipt history
        with Atlas' own matching and ambiguity rejection BEFORE the window is cut, so the matched
        receipt is always forwarded and only its slice-relative index reaches `Atlas.orient`."""
        if isinstance(follow_id, bool):
            raise ValueError("follow_id cannot be boolean")
        receipts = self.core_opened
        if follow_id is None or isinstance(follow_id, int):
            return bounded_receipts(receipts, follow_id)
        uid = self._offered_unit(follow_id)
        if uid is not None:
            if uid not in self._read_units:
                raise ValueError("follow_id pointer has no verified receipt in this session")
            return bounded_receipts(receipts, self._read_units[uid])
        from .engine import follow_receipt_index  # lazy: the session stays importable without engine

        return bounded_receipts(receipts, follow_receipt_index(self._pin.payload, receipts, follow_id))

    @property
    def calls(self) -> int:
        with self._lock:
            return self._calls

    @property
    def spent(self) -> int:
        with self._lock:
            return self._spent

    @property
    def attempted_calls(self) -> int:
        """Monotonic count of read attempts that reached host I/O reservation, verified or not.

        Unlike `calls` (verified opens; a failed read's reservation is released), this is never refunded: a
        reader that raises, returns wrong or unverified bytes, or loses the pin after I/O stays charged here.
        Reads refused before reservation (unknown / repeated pointer, exhausted budget, stale pin) are not attempts.
        It never feeds the budget checks or `remaining_*`."""
        with self._lock:
            return self._attempted_calls

    @property
    def attempted_bytes(self) -> int:
        """Monotonic sum of the requested span sizes of every attempt counted by `attempted_calls` (never refunded)."""
        with self._lock:
            return self._attempted_bytes

    @property
    def remaining_calls(self) -> int:
        """Read calls still available in this pinned session."""
        return max(0, self._max_calls - self.calls)

    @property
    def remaining_bytes(self) -> int:
        """Verified source bytes still available in this pinned session."""
        return max(0, self._max_bytes - self.spent)

    def read(self, pointer: Any) -> tuple[int, bytes] | None:
        """Fetch and verify one exact pointer; failed bytes never produce a receipt."""
        unit_id = getattr(pointer, "unit_id", None)
        with self._lock:
            self._require_current()  # pin + fence before reserving or starting host I/O
            if type(unit_id) is not int or unit_id not in self._pointers:
                raise ValueError("pointer was not returned by the bound orientation")
            pinned = self._pointers[unit_id]
            if pointer != pinned:
                raise ValueError("pointer fields do not match the bound Atlas unit")
            if unit_id in self._read_units:
                raise ValueError("pointer has already been read in this session")
            if unit_id in self._reading_units:
                raise ValueError("pointer is already being read in this session")
            derived = _is_derived(pinned)
            if derived:
                start, end, want = int(pinned.utf8_start), int(pinned.utf8_end), pinned.derived_span_sha256
                if self._verified_reader is None:
                    raise ValueError("derived (PDF/DOCX) pointers need a verified_reader, not a raw fetch_range")
            else:
                start, end, want = int(pinned.byte_start), int(pinned.byte_end), pinned.sha256
            expected_size = end - start
            if self._calls >= self._max_calls or self._spent + expected_size > self._max_bytes:
                return None
            # Reserve atomically before host I/O; every failure below releases this reservation.
            self._reading_units.add(unit_id)
            self._calls += 1
            self._spent += expected_size
            self._attempted_calls += 1  # never released in `finally` below
            self._attempted_bytes += expected_size

        committed = False
        try:
            if self._verified_reader is not None:
                raw = self._verified_reader(pinned)
            else:
                raw = self._fetch_range(
                    str(pinned.source_id),
                    str(pinned.source_version),
                    start,
                    end,
                )
            self._require_current()  # check pin & fence immediately after host I/O before validating bytes
            if type(raw) is not bytes:
                raise ValueError("expected range bytes")
            if len(raw) != expected_size:
                raise ValueError("wrong range length")
            digest = sha256(raw).hexdigest()
            if digest != want:
                raise ValueError("unverified pointer range")

            if derived:
                row = {k: getattr(pinned, k) for k in _DERIVED_RECEIPT_FIELDS}
                row.update(epoch_id=self.epoch_id, data_version=self.data_version)
            else:
                row = {
                    "source_id": pinned.source_id,
                    "byte_start": start,
                    "byte_end": end,
                    "sha256": digest,
                    "epoch_id": self.epoch_id,
                    "data_version": self.data_version,
                    "chunk_sha256s": [digest],
                }
            if self._snapshot_lineage_id or self._loaded_manifest_sha256 or self._generation_instance_id:
                row["snapshot_lineage_id"] = self._snapshot_lineage_id
                row["loaded_manifest_sha256"] = self._loaded_manifest_sha256
            if self._generation_instance_id:
                row["generation_instance_id"] = self._generation_instance_id
            with self._lock:
                self._require_current()
                self._read_units[unit_id] = len(self._opened)
                self._opened.append(row)
                self._reading_units.discard(unit_id)
                committed = True
            return start, raw
        finally:
            if not committed:
                with self._lock:
                    self._reading_units.discard(unit_id)
                    self._calls -= 1
                    self._spent -= expected_size

    def orient(
        self,
        query: str,
        *,
        follow_id: str | int | None = None,
        include_opened: bool = False,
        **kwargs: Any,
    ) -> Any:
        """Run another orientation on this pin and retain its offers and read budget.

        include_opened ranks previously verified pointers again for a fresh answer;
        it does not reset receipts, allow a second physical read, or follow a receipt.
        Forwards the bounded receipt view; `follow_id` is resolved against the full session list.
        """
        self._require_current()
        if "opened" in kwargs or "follow_id" in kwargs:
            raise ValueError("opened and follow_id are owned by this read session")
        if include_opened and follow_id is not None:
            raise ValueError("cannot follow a receipt while including opened pointers")
        opened, forwarded_follow = ([], None) if include_opened else self.forwarded_receipts(follow_id)
        result = self._atlas.orient(
            query,
            opened=opened or None,
            follow_id=forwarded_follow,
            **kwargs,
        )
        self._register_orientation(result)
        return result

    def orient_after_read(
        self,
        query: str,
        *,
        follow_id: str | int | None = None,
        **kwargs: Any,
    ) -> Any:
        """Re-orient with these verified receipts and follow the latest read by default."""
        self._require_current()
        if not self._opened:
            raise ValueError("no verified pointer ranges are available to follow")
        selected = len(self._opened) - 1 if follow_id is None else follow_id
        return self.orient(query, follow_id=selected, **kwargs)

