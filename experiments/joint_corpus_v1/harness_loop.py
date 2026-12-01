"""Multi-call, source-pinned session for the joint-corpus atlas.

This is a routing tool for an external harness, not an answer model. Route
views are attempts to find evidence for obligations; they are never counted as
obligations themselves. Exact reads remain byte-verified evidence, and the
host decides whether that evidence supports an answer.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
from pathlib import Path
from time import perf_counter
from types import MappingProxyType
from typing import Callable, Iterable, Mapping

import torch

from experiments.joint_corpus_v1.atlas import CorpusAtlas
from experiments.joint_corpus_v1.embedder import fingerprint_tokenizer
from experiments.memory.verified_source_tool import SourceSpan, VerifiedSourceTool


ROUTE_RELATIONS = frozenset({
    "rewrite", "disambiguation", "counterevidence", "decomposition", "new_need",
})
OBLIGATION_SCHEMA = "lsr-joint-corpus-obligations-v1"


class EpisodeBudgetExceeded(RuntimeError):
    """Raised when a tool or harness-model call would exceed its episode cap."""


def _canonical_json(value: object) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _is_sha256(value: object) -> bool:
    return (isinstance(value, str) and len(value) == 64
            and all(character in "0123456789abcdef" for character in value))


def _source_snapshot_seal(
    dataset_manifest_sha256: str,
    versions: Mapping[str, str],
    collection_revisions: Mapping[str, str],
    locators: Mapping[tuple[str, str], Mapping[str, object]],
) -> str:
    body = {
        "dataset_manifest_sha256": dataset_manifest_sha256,
        "versions": dict(sorted(versions.items())),
        "collection_revisions": dict(sorted(collection_revisions.items())),
        "locators": [dict(locators[key]) for key in sorted(locators)],
    }
    return hashlib.sha256(_canonical_json(body).encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class FrozenObligation:
    id: str
    required: bool
    alternatives: tuple[tuple[str, ...], ...]

    def as_dict(self) -> dict:
        return {
            "id": self.id,
            "required": self.required,
            "alternatives": [{"all": list(group)} for group in self.alternatives],
        }


@dataclass(frozen=True)
class FrozenObligationManifest:
    """Pre-run task denominator and OR-of-AND support annotations."""

    task_id: str
    obligations: tuple[FrozenObligation, ...]
    manifest_sha256: str

    def __post_init__(self) -> None:
        if not isinstance(self.task_id, str) or not self.task_id.strip():
            raise ValueError("manifest needs a task ID")
        if not isinstance(self.obligations, tuple) or not self.obligations:
            raise ValueError("manifest needs at least one frozen obligation")
        seen: set[str] = set()
        has_required = False
        for item in self.obligations:
            if not isinstance(item, FrozenObligation):
                raise TypeError("obligations must be frozen obligation records")
            if (not isinstance(item.id, str) or not item.id.strip()
                    or item.id in seen or type(item.required) is not bool
                    or not isinstance(item.alternatives, tuple)):
                raise ValueError("invalid or duplicate obligation annotation")
            seen.add(item.id)
            has_required = has_required or item.required
            for group in item.alternatives:
                if (not isinstance(group, tuple) or not group
                        or any(not isinstance(span_id, str) or not span_id.strip()
                               for span_id in group)
                        or len(set(group)) != len(group)):
                    raise ValueError("each alternative must contain a nonempty unique all-of span set")
        if not has_required:
            raise ValueError("manifest must contain at least one required obligation")
        expected = hashlib.sha256(_canonical_json(self.as_dict()).encode("utf-8")).hexdigest()
        if self.manifest_sha256 != expected:
            raise ValueError("obligation manifest digest does not match its contents")

    @property
    def obligation_ids(self) -> frozenset[str]:
        return frozenset(item.id for item in self.obligations)

    @property
    def required_obligation_ids(self) -> frozenset[str]:
        return frozenset(item.id for item in self.obligations if item.required)

    @property
    def support_annotated_obligation_ids(self) -> frozenset[str]:
        return frozenset(item.id for item in self.obligations if item.alternatives)

    def as_dict(self) -> dict:
        return {
            "schema": OBLIGATION_SCHEMA,
            "task_id": self.task_id,
            "obligations": [item.as_dict() for item in self.obligations],
        }

    @classmethod
    def from_payload(cls, payload: Mapping[str, object]) -> "FrozenObligationManifest":
        if set(payload) != {"schema", "task_id", "obligations"}:
            raise ValueError("obligation manifest must contain only schema, task_id, and obligations")
        if payload.get("schema") != OBLIGATION_SCHEMA:
            raise ValueError("unknown obligation manifest schema")
        task_id = payload.get("task_id")
        rows = payload.get("obligations")
        if not isinstance(task_id, str) or not task_id.strip() or not isinstance(rows, list) or not rows:
            raise ValueError("manifest needs a task ID and at least one frozen obligation")
        obligations = []
        seen = set()
        for row in rows:
            if not isinstance(row, Mapping) or set(row) != {"id", "required", "alternatives"}:
                raise ValueError("each obligation needs exactly id, required, and alternatives")
            obligation_id = row["id"]
            required = row["required"]
            alternatives = row["alternatives"]
            if (not isinstance(obligation_id, str) or not obligation_id.strip()
                    or obligation_id in seen or type(required) is not bool
                    or not isinstance(alternatives, list)):
                raise ValueError("invalid or duplicate obligation annotation")
            groups = []
            for alternative in alternatives:
                if (not isinstance(alternative, Mapping) or set(alternative) != {"all"}
                        or not isinstance(alternative["all"], list) or not alternative["all"]
                        or any(not isinstance(item, str) or not item.strip()
                               for item in alternative["all"])
                        or len(set(alternative["all"])) != len(alternative["all"])):
                    raise ValueError("each alternative must contain a nonempty unique all-of span set")
                groups.append(tuple(alternative["all"]))
            seen.add(obligation_id)
            obligations.append(FrozenObligation(obligation_id, required, tuple(groups)))
        if not any(item.required for item in obligations):
            raise ValueError("manifest must contain at least one required obligation")
        normalized = {
            "schema": OBLIGATION_SCHEMA,
            "task_id": task_id,
            "obligations": [item.as_dict() for item in obligations],
        }
        digest = hashlib.sha256(_canonical_json(normalized).encode("utf-8")).hexdigest()
        return cls(task_id, tuple(obligations), digest)

    @classmethod
    def from_file(cls, path: str | Path) -> "FrozenObligationManifest":
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        if not isinstance(payload, Mapping):
            raise ValueError("obligation manifest must be a JSON object")
        return cls.from_payload(payload)


@dataclass
class EpisodeBudget:
    """Shared per-task limits and cost ledger, reusable across comparison arms.

    `max_total_model_tokens` is enforced against full input+output usage
    reported by the outer harness. Tool payload and embedding-token counts are
    also recorded as separate diagnostics to avoid pretending that this module
    knows the harness provider's accounting rules.
    """

    max_total_calls: int = 12
    max_tool_calls: int = 12
    max_evidence_tokens: int = 2048
    max_total_model_tokens: int | None = None
    tokenizer_fingerprint: str = "whitespace-split-v1"
    tool_calls: int = 0
    route_calls: int = 0
    read_calls: int = 0
    model_calls: int = 0
    model_tokens: int = 0
    evidence_tokens: int = 0
    tool_payload_tokens: int = 0
    source_bytes_hashed: int = 0
    invalid_reasons: list[str] = field(default_factory=list)
    _token_count: Callable[[str], int] = field(default=lambda text: len(text.split()), repr=False)
    _pending_model_reservation: tuple[int, int] | None = field(default=None, init=False, repr=False)

    def __post_init__(self) -> None:
        if (self.max_total_calls <= 0 or self.max_tool_calls <= 0
                or self.max_tool_calls > self.max_total_calls or self.max_evidence_tokens < 0):
            raise ValueError("call limits must be positive and consistent; evidence limit must be nonnegative")
        if self.max_total_model_tokens is not None and self.max_total_model_tokens <= 0:
            raise ValueError("total model-token limit must be positive")
        if not isinstance(self.tokenizer_fingerprint, str) or not self.tokenizer_fingerprint.strip():
            raise ValueError("a frozen tokenizer fingerprint is required")

    def _count_json(self, value: object) -> int:
        result = self._token_count(_canonical_json(value))
        if type(result) is not int or result < 0:
            raise ValueError("token counter must return a nonnegative integer")
        return result

    def begin_tool_call(self, operation: str, request: object) -> None:
        if self.invalid_reasons:
            raise EpisodeBudgetExceeded("episode is invalid after a model-budget overrun")
        if self._pending_model_reservation is not None:
            raise EpisodeBudgetExceeded("settle or cancel the reserved model call before using a tool")
        if self.tool_calls >= self.max_tool_calls:
            raise EpisodeBudgetExceeded("per-episode tool-call budget exhausted")
        if self.tool_calls + self.model_calls >= self.max_total_calls:
            raise EpisodeBudgetExceeded("per-episode total call budget exhausted")
        request_tokens = self._count_json(request)
        self.tool_calls += 1
        if operation == "route_view":
            self.route_calls += 1
        elif operation == "read_exact":
            self.read_calls += 1
        else:
            raise ValueError(f"unknown tool operation: {operation}")
        self.tool_payload_tokens += request_tokens

    def invalidate(self, reason: str) -> None:
        if not isinstance(reason, str) or not reason.strip():
            raise ValueError("an episode invalidation needs a reason")
        if reason not in self.invalid_reasons:
            self.invalid_reasons.append(reason)

    @property
    def has_pending_model_reservation(self) -> bool:
        return self._pending_model_reservation is not None

    def finish_tool_call(self, response: object) -> int:
        tokens = self._count_json(response)
        self.tool_payload_tokens += tokens
        return tokens

    def account_evidence(self, tokens: int, source_bytes_hashed: int) -> bool:
        if (type(tokens) is not int or tokens < 0 or type(source_bytes_hashed) is not int
                or source_bytes_hashed < 0):
            raise ValueError("evidence costs must be nonnegative integers")
        self.source_bytes_hashed += source_bytes_hashed
        if self.evidence_tokens + tokens > self.max_evidence_tokens:
            return False
        self.evidence_tokens += tokens
        return True

    def reserve_model_call(self, *, input_tokens: int, max_output_tokens: int) -> None:
        """Reserve a generation before sending it to the harness model."""
        if (type(input_tokens) is not int or input_tokens < 0
                or type(max_output_tokens) is not int or max_output_tokens < 0):
            raise ValueError("model call reservation must use nonnegative integer token counts")
        if self._pending_model_reservation is not None:
            raise EpisodeBudgetExceeded("settle the prior model call before reserving another")
        if self.invalid_reasons:
            raise EpisodeBudgetExceeded("episode is invalid after a model-budget overrun")
        if self.tool_calls + self.model_calls >= self.max_total_calls:
            raise EpisodeBudgetExceeded("per-episode total call budget exhausted")
        if (self.max_total_model_tokens is not None
                and self.model_tokens + input_tokens + max_output_tokens
                > self.max_total_model_tokens):
            raise EpisodeBudgetExceeded("model call will exceed the per-episode token budget")
        self._pending_model_reservation = (input_tokens, max_output_tokens)

    def cancel_model_call_reservation(self) -> None:
        if self._pending_model_reservation is None:
            raise EpisodeBudgetExceeded("there is no pending model-call reservation to cancel")
        self._pending_model_reservation = None

    def record_model_usage(self, *, input_tokens: int, output_tokens: int) -> None:
        if (type(input_tokens) is not int or input_tokens < 0
                or type(output_tokens) is not int or output_tokens < 0):
            raise ValueError("model input and output usage must be nonnegative integers")
        reservation = self._pending_model_reservation
        if reservation is None:
            raise EpisodeBudgetExceeded("model usage must settle a preflight reservation")
        reserved_input, reserved_output = reservation
        self._pending_model_reservation = None
        self.model_calls += 1
        self.model_tokens += input_tokens + output_tokens
        if input_tokens > reserved_input or output_tokens > reserved_output:
            self.invalidate("provider usage exceeded preflight reservation")
            raise EpisodeBudgetExceeded("provider usage exceeded the preflight model-call reservation")
        if self.tool_calls + self.model_calls > self.max_total_calls:
            self.invalidate("total calls exceeded configured cap")
            raise EpisodeBudgetExceeded("per-episode total call budget exceeded")
        if (self.max_total_model_tokens is not None
                and self.model_tokens > self.max_total_model_tokens):
            self.invalidate("model tokens exceeded configured cap")
            raise EpisodeBudgetExceeded("per-episode total model-token budget exceeded")

    def receipt(self) -> dict:
        return {
            "tool_calls": self.tool_calls,
            "route_calls": self.route_calls,
            "read_calls": self.read_calls,
            "model_calls": self.model_calls,
            "model_input_output_tokens": self.model_tokens,
            "tokenizer_fingerprint": self.tokenizer_fingerprint,
            "tool_payload_tokens_diagnostic": self.tool_payload_tokens,
            "delivered_evidence_tokens": self.evidence_tokens,
            "source_bytes_hashed_in_memory": self.source_bytes_hashed,
            "episode_valid": not self.invalid_reasons,
            "invalid_reasons": list(self.invalid_reasons),
            "limits": {
                "tool_calls": self.max_tool_calls,
                "total_calls": self.max_total_calls,
                "total_model_tokens": self.max_total_model_tokens,
                "evidence_tokens": self.max_evidence_tokens,
            },
        }


@dataclass(frozen=True)
class PinnedCorpusSources:
    """Trusted source bytes and exact indexed locators from one pinned atlas."""

    versions: Mapping[str, str]
    content: Mapping[str, bytes]
    collection_revisions: Mapping[str, str]
    locators: Mapping[tuple[str, str], Mapping[str, object]]
    dataset_manifest_sha256: str
    snapshot_sha256: str
    verifier: VerifiedSourceTool

    def __post_init__(self) -> None:
        if not isinstance(self.versions, Mapping) or not isinstance(self.content, Mapping):
            raise TypeError("pinned source versions and content must be mappings")
        if not isinstance(self.collection_revisions, Mapping) or not isinstance(self.locators, Mapping):
            raise TypeError("pinned source revisions and locators must be mappings")
        if type(self.verifier) is not VerifiedSourceTool:
            raise TypeError("pinned source verifier must be the trusted VerifiedSourceTool")
        versions = dict(self.versions)
        content = dict(self.content)
        revisions = dict(self.collection_revisions)
        if (any(not isinstance(key, str) or not key for key in versions)
                or any(not _is_sha256(value) for value in versions.values())):
            raise ValueError("pinned source versions must map IDs to SHA-256 digests")
        if any(not isinstance(key, str) or not key or type(value) is not bytes
               for key, value in content.items()):
            raise ValueError("pinned source content must map IDs to immutable bytes")
        if (any(not isinstance(key, str) or not key for key in revisions)
                or any(not isinstance(value, str) or not value for value in revisions.values())):
            raise ValueError("pinned collection revisions must be nonempty strings")
        locators = {}
        for key, value in self.locators.items():
            if (not isinstance(key, tuple) or len(key) != 2
                    or any(not isinstance(part, str) or not part for part in key)
                    or not isinstance(value, Mapping)):
                raise ValueError("pinned source locators must be keyed objects")
            row = dict(value)
            if any(not isinstance(name, str) or not name for name in row):
                raise ValueError("pinned source locator fields must have string names")
            if any(item is not None and type(item) not in (str, int, float, bool)
                   for item in row.values()):
                raise ValueError("pinned source locator fields must be immutable scalar values")
            locators[key] = MappingProxyType(row)
        if set(versions) != set(content):
            raise ValueError("pinned source versions and content must have the same source IDs")
        for source_id, raw in content.items():
            if hashlib.sha256(raw).hexdigest() != versions[source_id]:
                raise ValueError(f"pinned source content hash differs for {source_id}")
        if not self.verifier.matches_content_snapshot(versions, content):
            raise ValueError("pinned source verifier differs from the immutable content snapshot")
        if not _is_sha256(self.dataset_manifest_sha256) or not _is_sha256(self.snapshot_sha256):
            raise ValueError("pinned source manifest and snapshot seals must be SHA-256 digests")
        expected_snapshot = _source_snapshot_seal(
            self.dataset_manifest_sha256, versions, revisions, locators,
        )
        if self.snapshot_sha256 != expected_snapshot:
            raise ValueError("pinned source snapshot digest does not match its immutable maps")
        object.__setattr__(self, "versions", MappingProxyType(versions))
        object.__setattr__(self, "content", MappingProxyType(content))
        object.__setattr__(self, "collection_revisions", MappingProxyType(revisions))
        object.__setattr__(self, "locators", MappingProxyType(locators))

    @classmethod
    def from_datasets(
        cls,
        datasets: Iterable[object],
        dataset_manifests: Mapping[str, object],
        atlas_records: Iterable[Mapping[str, object]],
        *,
        expected_locator_count: int | None = None,
    ) -> "PinnedCorpusSources":
        datasets = tuple(datasets)
        if not isinstance(dataset_manifests, Mapping) or not dataset_manifests:
            raise ValueError("pinned source construction needs atlas dataset manifests")
        normalized_manifests = json.loads(_canonical_json(dataset_manifests))
        manifest_digest = hashlib.sha256(
            _canonical_json(normalized_manifests).encode("utf-8")
        ).hexdigest()
        versions: dict[str, str] = {}
        content: dict[str, bytes] = {}
        revisions: dict[str, str] = {}
        expected_rows: dict[tuple[str, str], dict[str, object]] = {}
        source_uris: dict[str, str | None] = {}
        dataset_names = set()
        for dataset in datasets:
            name = str(getattr(dataset, "name"))
            if name in dataset_names:
                raise ValueError(f"duplicate pinned dataset {name}")
            dataset_names.add(name)
            revision = str(getattr(dataset, "revision"))
            expected = dataset_manifests.get(name)
            if not isinstance(expected, Mapping):
                raise ValueError(f"atlas has no pinned dataset manifest for {name}")
            if expected.get("revision") != revision:
                raise ValueError(f"cached {name} revision differs from the atlas generation")
            files = {str(k).replace("/", "\\"): str(v)
                     for k, v in dict(expected.get("files_sha256", {})).items()}
            actual_files = {str(k).replace("/", "\\"): str(v)
                            for k, v in dict(getattr(dataset, "source_files", {})).items()}
            if files != actual_files:
                raise ValueError(f"cached {name} source-file hashes differ from the atlas generation")
            revisions[name] = revision
            for chunk in getattr(dataset, "chunks"):
                if str(getattr(chunk, "revision", "")) != revision:
                    raise ValueError(f"{name} source row has an unexpected revision")
                source_id = f"{name}:{getattr(chunk, 'source_id')}"
                chunk_id = f"{name}:{getattr(chunk, 'chunk_id')}"
                start = getattr(chunk, "start_char", 0)
                end = getattr(chunk, "end_char", None)
                body = str(getattr(chunk, "text"))
                uri = getattr(chunk, "source_uri", None)
                if source_id in source_uris and source_uris[source_id] != uri:
                    raise ValueError(f"conflicting source URIs for {source_id}")
                source_uris[source_id] = uri
                if chunk_id != source_id or start != 0 or end is not None:
                    raise ValueError(
                        "cached evaluation adapter requires one full-document row per source; "
                        "chunked corpora need an original full-source snapshot and locator table"
                    )
                raw = body.encode("utf-8")
                if source_id in content:
                    raise ValueError(f"duplicate full-source row for {source_id}")
                content[source_id] = raw
                versions[source_id] = hashlib.sha256(raw).hexdigest()
                row_key = (name, chunk_id)
                if row_key in expected_rows:
                    raise ValueError(f"duplicate source row {chunk_id}")
                expected_rows[row_key] = {
                    "chunk_id": chunk_id,
                    "source_id": source_id,
                    "collection": name,
                    "source_uri": uri,
                    "revision": revision,
                    "start_char": start,
                    "end_char": end,
                }
        if not versions:
            raise ValueError("pinned source snapshot is empty")
        if dataset_names != set(normalized_manifests):
            raise ValueError("cached dataset set differs from the atlas manifest roster")
        atlas_rows = {}
        for row in atlas_records:
            if not isinstance(row, Mapping):
                raise ValueError("atlas locator rows must be objects")
            key = (str(row.get("collection", "")), str(row.get("chunk_id", "")))
            if key in atlas_rows:
                raise ValueError(f"duplicate atlas locator {key[1]}")
            atlas_rows[key] = row
        locators = {}
        for key, expected_row in expected_rows.items():
            row = atlas_rows.get(key)
            if row is None:
                raise ValueError(f"source snapshot is missing indexed locator {expected_row['chunk_id']}")
            for field_name, value in expected_row.items():
                if row.get(field_name) != value:
                    raise ValueError(f"indexed locator mismatch for {expected_row['chunk_id']}: {field_name}")
            raw = content[str(expected_row["source_id"])]
            span_digest = hashlib.sha256(raw).hexdigest()
            locators[key] = {**expected_row, "span_sha256": span_digest}
        if expected_locator_count is not None and len(locators) != expected_locator_count:
            raise ValueError("pinned locator count differs from the atlas generation")
        if len(locators) != len(atlas_rows):
            raise ValueError("atlas contains a locator outside the pinned dataset snapshot")
        seal = _source_snapshot_seal(manifest_digest, versions, revisions, locators)
        verifier = VerifiedSourceTool.from_content(versions, content)
        return cls(versions, content, revisions, locators, manifest_digest, seal, verifier)

    def validate_against_atlas(self, atlas: CorpusAtlas) -> None:
        """Bind the caller-supplied source snapshot to this exact atlas generation."""
        dataset_manifests = atlas.metadata.get("dataset_manifests")
        if not isinstance(dataset_manifests, Mapping) or not dataset_manifests:
            raise ValueError("atlas generation has no pinned dataset manifest roster")
        manifest_digest = hashlib.sha256(
            _canonical_json(dataset_manifests).encode("utf-8")
        ).hexdigest()
        if manifest_digest != self.dataset_manifest_sha256:
            raise ValueError("source snapshot dataset-manifest digest differs from the atlas generation")
        expected_revisions = {
            str(name): str(manifest.get("revision", ""))
            for name, manifest in dataset_manifests.items()
            if isinstance(manifest, Mapping)
        }
        if expected_revisions != dict(self.collection_revisions):
            raise ValueError("source snapshot collection revisions differ from the atlas generation")
        atlas_rows = {}
        for row in atlas.records:
            if not isinstance(row, Mapping):
                raise ValueError("atlas locator rows must be objects")
            key = (str(row.get("collection", "")), str(row.get("chunk_id", "")))
            if key in atlas_rows:
                raise ValueError(f"duplicate atlas locator {key[1]}")
            atlas_rows[key] = row
        if set(atlas_rows) != set(self.locators):
            raise ValueError("source snapshot locator keys differ from the atlas generation")
        if len(self.locators) != atlas.metadata.get("source_count"):
            raise ValueError("source snapshot locator count differs from the atlas generation")
        locator_fields = (
            "chunk_id", "source_id", "collection", "source_uri", "revision",
            "start_char", "end_char",
        )
        for key, locator in self.locators.items():
            row = atlas_rows[key]
            for name in locator_fields:
                if row.get(name) != locator.get(name):
                    raise ValueError(f"source snapshot locator differs from atlas at {key[1]}: {name}")
            source_id = str(locator.get("source_id", ""))
            if (source_id not in self.versions
                    or locator.get("span_sha256") != self.versions[source_id]):
                raise ValueError(f"source snapshot span seal differs from atlas locator {key[1]}")
        expected_snapshot = _source_snapshot_seal(
            manifest_digest, self.versions, self.collection_revisions, self.locators,
        )
        if expected_snapshot != self.snapshot_sha256:
            raise ValueError("source snapshot seal failed atlas binding validation")

    def verify_candidate(self, candidate: Mapping[str, object], *, max_source_bytes: int | None = None) -> dict:
        collection = candidate.get("collection")
        chunk_id = candidate.get("chunk_id")
        if not isinstance(collection, str) or not isinstance(chunk_id, str):
            return {"status": "INVALID_LOCATOR", "source_bytes_read": 0}
        expected = self.locators.get((collection, chunk_id))
        if expected is None:
            return {"status": "UNKNOWN_LOCATOR", "source_bytes_read": 0}
        for field_name in ("chunk_id", "source_id", "collection", "source_uri", "revision",
                           "start_char", "end_char"):
            if candidate.get(field_name) != expected.get(field_name):
                return {"status": "LOCATOR_MISMATCH", "source_bytes_read": 0}
        source_id = str(expected["source_id"])
        raw = self.content[source_id]
        start, end = 0, len(raw.decode("utf-8"))
        try:
            pointer = SourceSpan.from_characters(source_id, raw, start, end)
        except (TypeError, ValueError, UnicodeDecodeError):
            return {"status": "INVALID_SPAN", "source_bytes_read": 0}
        if pointer.span_sha256 != expected["span_sha256"]:
            return {"status": "INDEXED_SPAN_MISMATCH", "source_bytes_read": 0}
        result = self.verifier.verify(pointer, max_source_bytes=max_source_bytes)
        if not isinstance(result, Mapping):
            return {"status": "INVALID_VERIFIER_RESULT", "source_bytes_read": 0}
        expected_pointer = {
            "source_id": pointer.source_id,
            "version_sha256": pointer.version_sha256,
            "start_byte": pointer.start_byte,
            "end_byte": pointer.end_byte,
            "span_sha256": pointer.span_sha256,
            "start_character": pointer.start_character,
            "end_character": pointer.end_character,
        }
        source_bytes_read = result.get("source_bytes_read")
        status = result.get("status")
        if (not isinstance(status, str) or not status
                or result.get("pointer") != expected_pointer
                or type(source_bytes_read) is not int
                or not 0 <= source_bytes_read <= len(raw)):
            return {"status": "VERIFIER_OUTPUT_MISMATCH", "source_bytes_read": 0}
        if status != "VERIFIED_SOURCE_BYTES":
            # A rejection must never carry deliverable evidence, even if a
            # custom or faulty verifier includes a text field by mistake.
            return {
                "status": status,
                "pointer": expected_pointer,
                "source_bytes_read": source_bytes_read,
            }
        text = result.get("text")
        if (result.get("verification") != "BYTE_IDENTITY_ONLY"
                or result.get("role") != "EVIDENCE"
                or result.get("pointer") != expected_pointer
                or source_bytes_read != len(raw)
                or type(result.get("returned_utf8_bytes")) is not int
                or result.get("returned_utf8_bytes") != len(raw)
                or not isinstance(text, str)
                or text.encode("utf-8") != raw):
            return {"status": "VERIFIER_OUTPUT_MISMATCH",
                    "source_bytes_read": source_bytes_read}
        return dict(result)


class JointCorpusSession:
    """A multi-call atlas session pinned to explicit generation and source bytes."""

    def __init__(
        self,
        atlas: CorpusAtlas,
        sources: PinnedCorpusSources,
        query_embedder: object,
        *,
        obligation_manifest: FrozenObligationManifest,
        route_backend: Callable[[torch.Tensor, int], Mapping[str, object]] | None = None,
        route_backend_fingerprint: str | None = None,
        route_backend_cost_profile: Mapping[str, object] | None = None,
        token_count: Callable[[str], int] | None = None,
        tokenizer_fingerprint: str | None = None,
        budget: EpisodeBudget | None = None,
        max_source_bytes: int | None = None,
    ) -> None:
        sources.validate_against_atlas(atlas)
        self.atlas = atlas
        self.sources = sources
        self.query_embedder = query_embedder
        if route_backend is not None and not route_backend_fingerprint:
            raise ValueError("a custom route backend needs a frozen fingerprint")
        if route_backend is None and (route_backend_fingerprint is not None
                                      or route_backend_cost_profile is not None):
            raise ValueError("custom route backend metadata is only supplied with a custom backend")
        if route_backend is not None:
            if not isinstance(route_backend_cost_profile, Mapping):
                raise ValueError("a custom route backend needs an explicit cost profile")
            profile = dict(route_backend_cost_profile)
            if (profile.get("provider_model_calls_per_route") != 0
                    or profile.get("provider_tokens_per_route") != 0
                    or not isinstance(profile.get("compute_device"), str)
                    or not profile["compute_device"].strip()):
                raise ValueError(
                    "route backends must not make unmetered provider calls; report local compute_device"
                )
        else:
            profile = {
                "provider_model_calls_per_route": 0,
                "provider_tokens_per_route": 0,
                "compute_device": "atlas-local",
            }
        self.route_backend = route_backend
        self.route_backend_fingerprint = route_backend_fingerprint or ""
        self.route_backend_cost_profile = MappingProxyType(profile)
        self.route_compute_seconds = 0.0
        if not isinstance(obligation_manifest, FrozenObligationManifest):
            raise TypeError("a content-hashed frozen obligation manifest is required")
        self.obligation_manifest = obligation_manifest
        pinned_span_ids = {str(locator["chunk_id"]) for locator in sources.locators.values()}
        unresolved_span_ids = sorted({
            span_id
            for obligation in obligation_manifest.obligations
            for alternative in obligation.alternatives
            for span_id in alternative
            if span_id not in pinned_span_ids
        })
        if unresolved_span_ids:
            raise ValueError(
                "frozen support annotations refer to source IDs outside the pinned atlas: "
                + ", ".join(unresolved_span_ids[:5])
            )
        self.support_span_resolved_obligation_ids = frozenset(
            item.id for item in obligation_manifest.obligations
            if item.alternatives
        )
        if budget is None:
            counter = token_count or (lambda text: len(text.split()))
            fingerprint = tokenizer_fingerprint or "whitespace-split-v1"
            budget = EpisodeBudget(_token_count=counter, tokenizer_fingerprint=fingerprint)
        elif ((token_count is not None and token_count is not budget._token_count)
              or (tokenizer_fingerprint is not None
                  and tokenizer_fingerprint != budget.tokenizer_fingerprint)):
            raise ValueError("session and episode budget must share one tokenizer and fingerprint")
        self.budget = budget
        self.token_count = budget._token_count
        self.tokenizer_fingerprint = budget.tokenizer_fingerprint
        self.max_source_bytes = max_source_bytes
        self.generation_id = str(atlas.metadata.get("generation_id", ""))
        if not self.generation_id:
            raise ValueError("atlas generation must be explicit and immutable")
        self.atlas_manifest_sha256 = hashlib.sha256(
            _canonical_json(atlas.metadata).encode("utf-8")
        ).hexdigest()
        self.query_encoder_fingerprint = self._check_encoder_pin()
        if self.route_backend is None:
            self.route_backend_fingerprint = f"atlas-generation:{self.generation_id}"
        self._views: dict[str, dict] = {}
        self._candidate_handles: dict[str, dict] = {}
        self._offered_orientation_digests: set[str] = set()
        self._unscored_need_ids: set[str] = set()
        self.events: list[dict] = []

    @classmethod
    def open_saved(
        cls,
        atlas_root: str | Path,
        generation_id: str,
        sources: PinnedCorpusSources,
        query_embedder: object,
        **kwargs,
    ) -> "JointCorpusSession":
        if not generation_id:
            raise ValueError("an explicit atlas generation ID is required")
        atlas = CorpusAtlas.load(atlas_root, generation_id=generation_id, device="cpu")
        return cls(atlas, sources, query_embedder, **kwargs)

    def _check_encoder_pin(self) -> dict:
        expected = self.atlas.metadata.get("embedding_space")
        if not isinstance(expected, Mapping):
            raise ValueError("atlas generation has no embedding-space fingerprint")
        model_path = Path(str(getattr(self.query_embedder, "model_path", "")))
        repo_cache_name = model_path.parent.parent.name if len(model_path.parents) >= 2 else ""
        if repo_cache_name.startswith("models--"):
            normalized_model = repo_cache_name.removeprefix("models--").replace("--", "/")
        else:
            normalized_model = str(getattr(self.query_embedder, "model_id", ""))
        config_path = model_path / "config.json"
        config_sha256 = hashlib.sha256(config_path.read_bytes()).hexdigest() if config_path.is_file() else None
        tokenizer_id = fingerprint_tokenizer(self.query_embedder.tokenizer)
        actual = {
            "model": normalized_model,
            "snapshot": model_path.name,
            "width": getattr(self.query_embedder, "width", None),
            "max_length": getattr(self.query_embedder, "max_length", None),
            "model_config_sha256": config_sha256,
            "tokenizer_fingerprint": tokenizer_id,
        }
        for key in ("model", "snapshot", "width", "max_length", "model_config_sha256",
                    "tokenizer_fingerprint"):
            if key in expected and expected[key] != actual[key]:
                raise ValueError(f"query encoder {key} differs from the pinned atlas generation")
        expected_instruction = expected.get("query_instruction")
        actual_instruction = getattr(self.query_embedder, "query_text", lambda value: None)("{text}")
        if isinstance(expected_instruction, str) and actual_instruction is not None:
            normalized = expected_instruction.replace("\\n", "\n")
            if normalized != actual_instruction:
                raise ValueError("query instruction differs from the pinned atlas generation")
        pinned = {
            **actual,
            "query_instruction": actual_instruction,
        }
        pinned["fingerprint_sha256"] = hashlib.sha256(
            _canonical_json(pinned).encode("utf-8")
        ).hexdigest()
        return pinned

    def _count_text(self, text: str) -> int:
        value = self.token_count(text)
        if type(value) is not int or value < 0:
            raise ValueError("token counter must return a nonnegative integer")
        return value

    def route_view(
        self,
        *,
        query: str,
        view_id: str,
        relation: str,
        obligation_id: str | None,
        unscored_need_id: str | None = None,
        parent_view_id: str | None = None,
        candidate_count: int = 0,
        orientation_area_count: int = 3,
        examples_per_area: int = 1,
    ) -> dict:
        if not isinstance(query, str) or not query.strip() or not view_id:
            raise ValueError("route view needs a query and a unique ID")
        if view_id in self._views:
            raise ValueError("route view IDs must be unique within an episode")
        if relation not in ROUTE_RELATIONS:
            raise ValueError(f"relation must be one of {sorted(ROUTE_RELATIONS)}")
        if parent_view_id is not None and parent_view_id not in self._views:
            raise ValueError("parent route view is not part of this episode")
        if relation == "new_need":
            if obligation_id is not None or not unscored_need_id:
                raise ValueError("a new need requires its own unscored ID and no frozen obligation ID")
            if unscored_need_id in self._unscored_need_ids:
                raise ValueError("unscored need IDs must be unique when first introduced")
            if parent_view_id is None:
                raise ValueError("a new need must name the route view that prompted it")
        elif obligation_id is not None:
            if obligation_id not in self.obligation_manifest.obligation_ids or unscored_need_id is not None:
                raise ValueError("scored route views must reference one frozen obligation only")
        elif unscored_need_id not in self._unscored_need_ids:
            raise ValueError("follow-up views need either a frozen obligation or an existing unscored need ID")
        if parent_view_id is not None and relation != "new_need":
            parent = self._views[parent_view_id]
            if (obligation_id is not None and parent["obligation_id"] != obligation_id
                    or unscored_need_id is not None
                    and parent["unscored_need_id"] != unscored_need_id):
                raise ValueError("route view parent must belong to the same obligation lineage")
        if type(candidate_count) is not int or candidate_count < 0:
            raise ValueError("candidate_count must be a nonnegative integer")
        if (type(orientation_area_count) is not int or orientation_area_count <= 0
                or type(examples_per_area) is not int or examples_per_area <= 0):
            raise ValueError("orientation area and example counts must be positive integers")

        request = {
            "operation": "route_view",
            "view_id": view_id,
            "obligation_id": obligation_id,
            "unscored_need_id": unscored_need_id,
            "relation": relation,
            "parent_view_id": parent_view_id,
            "query": query,
            "candidate_count": candidate_count,
            "route_mode": "orientation_only" if candidate_count == 0 else "orientation_plus_candidates",
            "orientation_area_count": orientation_area_count,
            "examples_per_area": examples_per_area,
        }
        self.budget.begin_tool_call("route_view", request)
        started = perf_counter()
        try:
            vector = self.query_embedder.encode([query], query=True)[0]
            query_vector = torch.as_tensor(vector, dtype=torch.float32)
            if self.route_backend is None:
                representative_scan = min(256, examples_per_area * (len(self._views) + 2))
                route = self.atlas.route(
                    query_vector,
                    candidate_count=candidate_count,
                    slot_count=orientation_area_count,
                    examples_per_slot=representative_scan,
                )
            else:
                route = self.route_backend(query_vector, candidate_count)
            candidates = route.get("coarse_source_candidates")
            if not isinstance(candidates, list):
                raise ValueError("route backend must return coarse_source_candidates")
            handles = []
            for candidate in candidates[:candidate_count]:
                if not isinstance(candidate, Mapping):
                    raise ValueError("route backend returned a malformed candidate")
                handle = f"candidate-{len(self._candidate_handles) + 1:06d}"
                self._candidate_handles[handle] = {
                    "candidate": dict(candidate),
                    "view_id": view_id,
                    "obligation_id": obligation_id,
                    "unscored_need_id": unscored_need_id,
                    "role": "coarse_search_candidate",
                    "slot_id": None,
                }
                handles.append({
                    "handle": handle,
                    "rank": candidate["rank"],
                    "chunk_id": candidate.get("chunk_id"),
                    "collection": candidate.get("collection"),
                    "source_id": candidate.get("source_id"),
                    "source_uri": candidate.get("source_uri"),
                    "revision": candidate.get("revision"),
                    "start_char": candidate.get("start_char"),
                    "end_char": candidate.get("end_char"),
                    "approximate_similarity": candidate.get("approximate_similarity"),
                })
            route_areas = route.get("matching_latent_areas", [])
            if not isinstance(route_areas, list):
                raise ValueError("route backend matching_latent_areas must be a list")
            orientation_areas = []
            repeated_reference_count = 0
            for area in route_areas[:orientation_area_count]:
                if not isinstance(area, Mapping):
                    raise ValueError("route backend returned a malformed latent area")
                representatives = area.get("representative_sources", [])
                if not isinstance(representatives, list):
                    raise ValueError("latent area representative_sources must be a list")
                reference_handles = []
                selected_representatives = []
                for reference in representatives:
                    if not isinstance(reference, Mapping):
                        raise ValueError("latent area returned a malformed source pointer")
                    collection = str(reference.get("collection", ""))
                    chunk_id = str(reference.get("chunk_id", ""))
                    locator = self.sources.locators.get((collection, chunk_id))
                    if locator is None:
                        raise ValueError("latent area returned a representative outside the pinned source map")
                    for field_name in (
                        "chunk_id", "source_id", "collection", "source_uri", "revision",
                        "start_char", "end_char",
                    ):
                        if reference.get(field_name) != locator.get(field_name):
                            raise ValueError(
                                f"latent area representative differs from pinned locator: {field_name}"
                            )
                    digest = str(locator["span_sha256"])
                    if digest in self._offered_orientation_digests:
                        repeated_reference_count += 1
                        continue
                    handle = f"atlas-reference-{len(self._candidate_handles) + 1:06d}"
                    self._candidate_handles[handle] = {
                        "candidate": dict(reference),
                        "view_id": view_id,
                        "obligation_id": obligation_id,
                        "unscored_need_id": unscored_need_id,
                        "role": "orientation_representative",
                        "slot_id": area.get("slot_id"),
                    }
                    self._offered_orientation_digests.add(digest)
                    selected_representatives.append({
                        "handle": handle,
                        "collection": reference.get("collection"),
                        "source_id": reference.get("source_id"),
                    })
                    if len(selected_representatives) == examples_per_area:
                        break
                reference_handles.extend(selected_representatives)
                orientation_areas.append({
                    "slot_id": area.get("slot_id"),
                    "query_similarity": area.get("query_similarity"),
                    "supporting_chunk_count": area.get("supporting_chunk_count"),
                    "supporting_source_count": area.get("supporting_source_count"),
                    "collection_chunk_counts": area.get("collection_chunk_counts", {}),
                    "representative_sources": reference_handles,
                })
            atlas_summary = route.get("atlas", {})
            if not isinstance(atlas_summary, Mapping):
                raise ValueError("route backend atlas summary must be an object")
            likely_collections = route.get("likely_collections", {})
            if not isinstance(likely_collections, Mapping):
                raise ValueError("route backend likely_collections must be an object")
            area_collection_mix = route.get("area_collection_mix", {})
            if not isinstance(area_collection_mix, Mapping):
                raise ValueError("route backend area_collection_mix must be an object")
            collection_summary = ", ".join(
                f"{name} {float(weight):.0%}"
                for name, weight in sorted(
                    area_collection_mix.items(), key=lambda item: (-float(item[1]), str(item[0]))
                )[:3]
            ) or "not available"
            orientation_text = (
                f"The pinned corpus map covers {atlas_summary.get('source_count', 'an unknown number of')} "
                f"source rows across {len(atlas_summary.get('collections', {}))} collections. "
                f"This query matched {len(orientation_areas)} unlabeled latent areas. "
                f"Their uncalibrated collection mix is {collection_summary}. "
                "Open the representative-source handles to inspect exact pinned text, then use ordinary "
                "search for precise evidence. Area matches are routing hints, not proof of coverage."
            )
            result = {
                "status": "ROUTED_UNRESOLVED",
                "generation_id": self.generation_id,
                "route_backend_fingerprint": self.route_backend_fingerprint,
                "source_snapshot_sha256": self.sources.snapshot_sha256,
                "view_id": view_id,
                "obligation_id": obligation_id,
                "unscored_need_id": unscored_need_id,
                "coverage_scope": "unscored_novel" if unscored_need_id is not None else "frozen_obligation",
                "coverage_status": "unresolved",
                "coverage_note": "A route view is not an obligation or a coverage certificate.",
                "routing_signal": route.get("coverage_signal", {}).get("top_slot_similarity"),
                "orientation": {
                    "text": orientation_text,
                    "corpus": dict(atlas_summary),
                    "likely_collections": dict(likely_collections),
                    "area_collection_mix": dict(area_collection_mix),
                    "area_collection_mix_interpretation": route.get(
                        "area_collection_mix_interpretation",
                        "Uncalibrated composition of selected latent areas, not a relevance probability.",
                    ),
                    "latent_areas": orientation_areas,
                    "source_reference_count": sum(
                        len(area["representative_sources"]) for area in orientation_areas
                    ),
                    "repeated_source_reference_count": repeated_reference_count,
                    "repeat_policy": "previously offered exact source spans are omitted across views",
                    "status": "orientation_only_unresolved",
                },
                "candidates": handles,
            }
            payload_tokens = self.budget.finish_tool_call(result)
            elapsed = perf_counter() - started
            self.route_compute_seconds += elapsed
            self._views[view_id] = {
                "view_id": view_id,
                "obligation_id": obligation_id,
                "unscored_need_id": unscored_need_id,
                "relation": relation,
                "parent_view_id": parent_view_id,
                "candidate_handles": [item["handle"] for item in handles],
                "orientation_reference_handles": [
                    reference["handle"]
                    for area in orientation_areas
                    for reference in area["representative_sources"]
                ],
                "route_backend_fingerprint": self.route_backend_fingerprint,
            }
            self.events.append({
                **request,
                "call": self.budget.tool_calls,
                "candidate_handles": [item["handle"] for item in handles],
                "tool_payload_tokens": payload_tokens,
                "compute_seconds": elapsed,
            })
            if relation == "new_need":
                self._unscored_need_ids.add(str(unscored_need_id))
            return result
        except Exception as exc:
            elapsed = perf_counter() - started
            self.route_compute_seconds += elapsed
            self.budget.invalidate(f"route_view failed: {type(exc).__name__}")
            self.events.append({
                **request,
                "call": self.budget.tool_calls,
                "status": "ROUTE_ERROR",
                "error_type": type(exc).__name__,
                "error": str(exc)[:240],
                "compute_seconds": elapsed,
                "tool_payload_tokens": 0,
            })
            raise

    def read_exact(self, handle: str) -> dict:
        entry = self._candidate_handles.get(handle)
        candidate = entry["candidate"] if entry is not None else None
        request = {"operation": "read_exact", "handle": handle}
        self.budget.begin_tool_call("read_exact", request)
        try:
            if candidate is None:
                result = {"status": "UNKNOWN_HANDLE", "handle": handle, "coverage_status": "unresolved"}
                payload_tokens = self.budget.finish_tool_call(result)
                self.events.append({**request, "call": self.budget.tool_calls, "status": result["status"],
                                    "tool_payload_tokens": payload_tokens})
                return result

            verified = self.sources.verify_candidate(candidate, max_source_bytes=self.max_source_bytes)
            source_bytes = verified.get("source_bytes_read", 0)
            if type(source_bytes) is not int or source_bytes < 0:
                raise ValueError("verified source-byte count must be a nonnegative integer")
            text = verified.get("text")
            result = {
                "status": verified["status"],
                "handle": handle,
                "generation_id": self.generation_id,
                "source_snapshot_sha256": self.sources.snapshot_sha256,
                "view_id": entry["view_id"],
                "obligation_id": entry["obligation_id"],
                "unscored_need_id": entry["unscored_need_id"],
                "evidence_role": entry["role"],
                "latent_slot_id": entry["slot_id"],
                "coverage_scope": "unscored_novel" if entry["unscored_need_id"] is not None
                else "frozen_obligation",
                "source_id": candidate.get("source_id"),
                "collection": candidate.get("collection"),
                "source_uri": candidate.get("source_uri"),
                "revision": candidate.get("revision"),
                "start_byte": verified.get("pointer", {}).get("start_byte"),
                "end_byte": verified.get("pointer", {}).get("end_byte"),
                "span_sha256": verified.get("pointer", {}).get("span_sha256"),
                "source_bytes_hashed": source_bytes,
                "returned_utf8_bytes": verified.get("returned_utf8_bytes", 0),
                "verification": verified.get("verification", "NONE"),
                "coverage_status": "unresolved",
                "semantic_support": "UNASSESSED",
            }
            if isinstance(text, str):
                evidence_for_meter = {**result, "text": text}
                evidence_tokens = self._count_text(_canonical_json(evidence_for_meter))
                if not self.budget.account_evidence(evidence_tokens, source_bytes):
                    result.update({
                        "status": "EVIDENCE_TOKEN_BUDGET_EXHAUSTED",
                        "text": None,
                        "returned_utf8_bytes": 0,
                    })
                else:
                    result["text"] = text
                    result["delivered_evidence_tokens"] = evidence_tokens
            else:
                self.budget.source_bytes_hashed += source_bytes
            payload_tokens = self.budget.finish_tool_call(result)
            self.events.append({
                **request,
                "call": self.budget.tool_calls,
                "status": result["status"],
                "view_id": entry["view_id"],
                "obligation_id": entry["obligation_id"],
                "unscored_need_id": entry["unscored_need_id"],
                "evidence_role": entry["role"],
                "latent_slot_id": entry["slot_id"],
                "source_id": candidate.get("source_id"),
                "span_sha256": result.get("span_sha256"),
                "source_bytes_hashed": source_bytes,
                "delivered_evidence_tokens": result.get("delivered_evidence_tokens", 0),
                "tool_payload_tokens": payload_tokens,
            })
            return result
        except Exception as exc:
            self.budget.invalidate(f"read_exact failed: {type(exc).__name__}")
            self.events.append({
                **request,
                "call": self.budget.tool_calls,
                "status": "READ_ERROR",
                "view_id": entry["view_id"] if entry is not None else None,
                "error_type": type(exc).__name__,
                "error": str(exc)[:240],
                "tool_payload_tokens": 0,
            })
            raise

    def reserve_model_call(self, *, input_tokens: int, max_output_tokens: int) -> None:
        self.budget.reserve_model_call(
            input_tokens=input_tokens, max_output_tokens=max_output_tokens,
        )

    def cancel_model_call_reservation(self) -> None:
        self.budget.cancel_model_call_reservation()

    def record_model_usage(self, *, input_tokens: int, output_tokens: int) -> None:
        """Record full harness model usage after each generation.

        The caller should pass the model provider's input/output counts, which
        include conversation and tool messages as billed by that provider.
        """
        self.budget.record_model_usage(input_tokens=input_tokens, output_tokens=output_tokens)

    def receipt(self) -> dict:
        return {
            "generation_id": self.generation_id,
            "atlas_manifest_sha256": self.atlas_manifest_sha256,
            "source_snapshot_sha256": self.sources.snapshot_sha256,
            "query_encoder": self.query_encoder_fingerprint,
            "route_backend_fingerprint": self.route_backend_fingerprint,
            "route_backend_cost_profile": dict(self.route_backend_cost_profile),
            "route_compute_seconds": self.route_compute_seconds,
            "obligation_manifest": {
                "task_id": self.obligation_manifest.task_id,
                "sha256": self.obligation_manifest.manifest_sha256,
                "obligation_ids": sorted(self.obligation_manifest.obligation_ids),
                "required_obligation_ids": sorted(self.obligation_manifest.required_obligation_ids),
                "support_annotated_obligation_ids": sorted(
                    self.obligation_manifest.support_annotated_obligation_ids
                ),
                "support_span_resolved_obligation_ids": sorted(
                    self.support_span_resolved_obligation_ids
                ),
            },
            "tokenizer_fingerprint": self.tokenizer_fingerprint,
            "route_views": list(self._views.values()),
            "route_view_count": len(self._views),
            "frozen_obligation_count": len(self.obligation_manifest.required_obligation_ids),
            "unscored_need_ids": sorted(self._unscored_need_ids),
            "coverage_status": "unresolved_until_host_adjudication",
            "budget": self.budget.receipt(),
            "events": list(self.events),
        }


def require_matched_sessions(sessions: Iterable[JointCorpusSession]) -> dict:
    """Refuse a paired comparison with invalid, unsettled, or mismatched arms."""
    sessions = tuple(sessions)
    if len(sessions) < 2:
        raise ValueError("at least two sessions are required for a matched-arm comparison")
    for session in sessions:
        if session.budget.invalid_reasons:
            raise ValueError("comparison arms must be valid when the comparison is frozen")
        if session.budget.has_pending_model_reservation:
            raise ValueError("settle or cancel all model reservations before matching comparison arms")
        if session.budget.max_total_model_tokens is None:
            raise ValueError("matched comparisons require a finite total model-token cap")
        if (session.route_backend_cost_profile.get("provider_model_calls_per_route") != 0
                or session.route_backend_cost_profile.get("provider_tokens_per_route") != 0):
            raise ValueError("route backends must not hide provider model calls outside the episode ledger")
    first = sessions[0]
    signature = {
        "task_id": first.obligation_manifest.task_id,
        "obligation_manifest_sha256": first.obligation_manifest.manifest_sha256,
        "source_snapshot_sha256": first.sources.snapshot_sha256,
        "query_encoder_fingerprint": first.query_encoder_fingerprint["fingerprint_sha256"],
        "tokenizer_fingerprint": first.budget.tokenizer_fingerprint,
        "max_total_calls": first.budget.max_total_calls,
        "max_tool_calls": first.budget.max_tool_calls,
        "max_evidence_tokens": first.budget.max_evidence_tokens,
        "max_total_model_tokens": first.budget.max_total_model_tokens,
    }
    for session in sessions[1:]:
        candidate = {
            "task_id": session.obligation_manifest.task_id,
            "obligation_manifest_sha256": session.obligation_manifest.manifest_sha256,
            "source_snapshot_sha256": session.sources.snapshot_sha256,
            "query_encoder_fingerprint": session.query_encoder_fingerprint["fingerprint_sha256"],
            "tokenizer_fingerprint": session.budget.tokenizer_fingerprint,
            "max_total_calls": session.budget.max_total_calls,
            "max_tool_calls": session.budget.max_tool_calls,
            "max_evidence_tokens": session.budget.max_evidence_tokens,
            "max_total_model_tokens": session.budget.max_total_model_tokens,
        }
        if candidate != signature:
            raise ValueError("comparison arms do not share the same task, source pin, tokenizer, and budgets")
    return signature


def load_pinned_cached_sources(atlas: CorpusAtlas) -> PinnedCorpusSources:
    """Reopen the exact dataset revisions recorded in a saved atlas manifest."""
    from experiments.joint_corpus_v1.train_eval import _load_mteb, _load_nano_hotpot

    manifests = atlas.metadata.get("dataset_manifests")
    if not isinstance(manifests, Mapping) or not manifests:
        raise ValueError("atlas generation does not contain pinned dataset manifests")
    datasets = []
    for name, manifest in manifests.items():
        files = {str(key).replace("\\", "/")
                 for key in dict(manifest.get("files_sha256", {}))}
        if name == "nano_hotpotqa":
            dataset = _load_nano_hotpot(revision=str(manifest.get("revision", "")))
        else:
            train_split = "train" if "qrels/train.jsonl" in files else "test"
            test_split = "test" if "qrels/test.jsonl" in files else train_split
            dataset = _load_mteb(
                name, train_split, test_split, revision=str(manifest.get("revision", "")),
            )
        datasets.append(dataset)
    return PinnedCorpusSources.from_datasets(
        datasets,
        manifests,
        atlas.records,
        expected_locator_count=atlas.metadata.get("source_count"),
    )


def main(argv: list[str] | None = None) -> None:
    import argparse

    from experiments.joint_corpus_v1.embedder import Qwen3TextEmbedder
    from experiments.joint_corpus_v1.train_eval import DEFAULT_EMBEDDER_PATH

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--atlas-root", type=Path, required=True)
    parser.add_argument("--generation-id", required=True,
                        help="explicit immutable generation; CURRENT is not used")
    parser.add_argument("--obligation-manifest", type=Path, required=True,
                        help="pre-run frozen task denominator, hashed into the receipt")
    parser.add_argument("--obligation-id",
                        help="required obligation for all supplied route views; inferred only if there is one")
    parser.add_argument("--query", action="append", required=True,
                        help="one interpretation or post-read follow-up; repeat for more views")
    parser.add_argument("--embedder", type=Path, default=DEFAULT_EMBEDDER_PATH)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--candidate-count", type=int, default=0,
                        help="optional coarse candidates returned with the orientation map; default is map-only")
    parser.add_argument("--orientation-area-count", type=int, default=3)
    parser.add_argument("--examples-per-area", type=int, default=1)
    parser.add_argument("--read-per-view", type=int, default=0,
                        help="exact coarse-search candidate reads per view")
    parser.add_argument("--read-orientation-per-view", type=int, default=1,
                        help="exact representative-map reads per view")
    parser.add_argument("--max-calls", type=int, default=12)
    parser.add_argument("--evidence-token-budget", type=int, default=2048)
    args = parser.parse_args(argv)
    if (args.candidate_count < 0 or args.orientation_area_count <= 0 or args.examples_per_area <= 0
            or args.read_per_view < 0 or args.read_orientation_per_view < 0
            or args.max_calls <= 0 or args.evidence_token_budget < 0):
        raise ValueError("read count, call limit, and evidence-token budget must be nonnegative (calls positive)")

    atlas = CorpusAtlas.load(args.atlas_root, generation_id=args.generation_id, device="cpu")
    sources = load_pinned_cached_sources(atlas)
    embedder = Qwen3TextEmbedder(
        args.embedder,
        device=args.device,
        batch_size=1,
        max_length=int(atlas.metadata["embedding_space"]["max_length"]),
        local_files_only=True,
    )

    def count_tokens(text: str) -> int:
        return len(embedder.tokenizer(text, add_special_tokens=False)["input_ids"])

    obligation_manifest = FrozenObligationManifest.from_file(args.obligation_manifest)
    required_ids = obligation_manifest.required_obligation_ids
    if args.obligation_id is None:
        if len(required_ids) != 1:
            raise ValueError("pass --obligation-id when the frozen manifest has other than one required obligation")
        obligation_id = next(iter(required_ids))
    else:
        if args.obligation_id not in required_ids:
            raise ValueError("--obligation-id must name a required item in the frozen manifest")
        obligation_id = args.obligation_id
    tokenizer_id = fingerprint_tokenizer(embedder.tokenizer)

    budget = EpisodeBudget(
        max_total_calls=args.max_calls,
        max_tool_calls=args.max_calls,
        max_evidence_tokens=args.evidence_token_budget,
        tokenizer_fingerprint=tokenizer_id,
        _token_count=count_tokens,
    )
    session = JointCorpusSession(
        atlas,
        sources,
        embedder,
        obligation_manifest=obligation_manifest,
        token_count=count_tokens,
        tokenizer_fingerprint=tokenizer_id,
        budget=budget,
    )
    previous_view = None
    outputs = []
    for index, query in enumerate(args.query, start=1):
        view = session.route_view(
            query=query,
            view_id=f"view-{index}",
            relation="rewrite" if index == 1 else "disambiguation",
            obligation_id=obligation_id,
            parent_view_id=previous_view,
            candidate_count=args.candidate_count,
            orientation_area_count=args.orientation_area_count,
            examples_per_area=args.examples_per_area,
        )
        previous_view = f"view-{index}"
        orientation_references = [
            reference
            for area in view["orientation"]["latent_areas"]
            for reference in area["representative_sources"]
        ]
        orientation_reads = [session.read_exact(item["handle"])
                             for item in orientation_references[:args.read_orientation_per_view]]
        candidate_reads = [session.read_exact(item["handle"])
                           for item in view["candidates"][:args.read_per_view]]
        outputs.append({
            "route": view,
            "orientation_reads": orientation_reads,
            "candidate_reads": candidate_reads,
        })
    print(json.dumps({
        "scope": "joint-corpus multi-call orientation, routing, and pinned exact reads",
        "answer_generation": "external harness responsibility",
        "support_annotations_resolved_to_atlas_sources": (
            obligation_id in session.support_span_resolved_obligation_ids
        ),
        "source_snapshot_sha256": sources.snapshot_sha256,
        "token_counter": "pinned Qwen query tokenizer for this CLI run",
        "views": outputs,
        "receipt": session.receipt(),
    }, indent=2, ensure_ascii=True))


if __name__ == "__main__":
    main()
