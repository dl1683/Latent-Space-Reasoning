"""Read-only, in-process frozen-root prototype; not a durable WorldPin gate."""

from dataclasses import asdict, dataclass, field
from hashlib import sha256 as _sha256_bytes
import json
from os import fstat
from pathlib import Path
import sqlite3

from experiments.memory.corpus_binding_journal import JournaledCorpusWorkspace, _frame_digest
from experiments.memory.corpus_bindings import CorpusBindingMemory, CorpusRevision
from experiments.memory.native_task_episode import NativeTaskWorldPin
from experiments.memory.native_latent_recurrence import NativeSourceMemory
from experiments.memory.native_workspace import NativeWorkspace, NativeWorkspacePin
from experiments.memory.task_evidence import TaskWorld
from experiments.memory.verified_source_tool import (
    SourceSpan, VerifiedSourceTool, require_digest,
)


_SCHEMA = "lsr-frozen-root-prototype-v1"
_MAX_MANIFEST_BYTES = 64 * 1024


def _canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
                      allow_nan=False).encode("utf8")


@dataclass(frozen=True, slots=True)
class FrozenRootLimits:
    max_corpus_file_bytes: int
    max_corpus_events: int
    max_corpus_payload_bytes: int
    max_source_verification_bytes: int
    max_native_files: int
    max_native_read_bytes: int
    max_native_numeric_bytes: int
    max_native_logical_rows: int
    max_native_row_references: int
    max_native_history_rows: int
    max_native_replay_units: int

    def __post_init__(self):
        values = tuple(getattr(self, name) for name in self.__dataclass_fields__)
        if any(type(value) is not int or value < 0 for value in values):
            raise ValueError("frozen-root limits must be nonnegative integers")
        if (self.max_corpus_file_bytes < 1 or self.max_source_verification_bytes < 1
                or self.max_native_files < 1):
            raise ValueError("frozen-root file and source limits must be positive")


@dataclass(frozen=True, slots=True)
class FrozenRootManifest:
    """Immutable development manifest naming exact child histories and task binding."""

    corpus_revision: int
    corpus_frame_sha256: str
    corpus_journal_sha256: str
    source_versions: tuple[tuple[str, str], ...]
    source_spans: tuple[SourceSpan, ...]
    native_pin: NativeWorkspacePin
    native_task_pin_sha256: str
    runtime_sha256: str
    latent_steps: int
    limits: FrozenRootLimits
    manifest_sha256: str = field(init=False)

    def __post_init__(self):
        if type(self.corpus_revision) is not int or self.corpus_revision < 0:
            raise ValueError("frozen-root corpus revision must be nonnegative")
        if type(self.latent_steps) is not int or self.latent_steps < 0:
            raise ValueError("frozen-root latent-step allowance must be nonnegative")
        for digest in (self.corpus_frame_sha256, self.corpus_journal_sha256,
                       self.native_task_pin_sha256, self.runtime_sha256):
            require_digest(digest)
        if type(self.native_pin) is not NativeWorkspacePin:
            raise ValueError("frozen-root manifest requires an exact native child pin")
        if type(self.limits) is not FrozenRootLimits:
            raise ValueError("frozen-root manifest requires explicit read limits")
        if type(self.source_versions) is not tuple or type(self.source_spans) is not tuple:
            raise ValueError("frozen-root source versions and spans must be immutable tuples")
        version_ids = []
        for row in self.source_versions:
            if (type(row) is not tuple or len(row) != 2 or type(row[0]) is not str or not row[0]
                    or type(row[1]) is not str):
                raise ValueError("frozen-root source version row is malformed")
            require_digest(row[1])
            version_ids.append(row[0])
        if len(set(version_ids)) != len(version_ids):
            raise ValueError("frozen-root source version IDs must be unique")
        if any(type(span) is not SourceSpan for span in self.source_spans):
            raise ValueError("frozen-root span catalogue is malformed")
        versions = dict(self.source_versions)
        if any(versions.get(span.source_id) != span.version_sha256 for span in self.source_spans):
            raise ValueError("frozen-root spans must use the pinned source versions")
        if len(set(self.source_spans)) != len(self.source_spans):
            raise ValueError("frozen-root span catalogue contains duplicates")
        payload = self._payload()
        object.__setattr__(self, "manifest_sha256", _sha256_bytes(_canonical(payload)).hexdigest())

    def _payload(self):
        return {
            "schema": _SCHEMA,
            "corpus_revision": self.corpus_revision,
            "corpus_frame_sha256": self.corpus_frame_sha256,
            "corpus_journal_sha256": self.corpus_journal_sha256,
            "source_versions": [list(row) for row in self.source_versions],
            "source_spans": [asdict(span) for span in self.source_spans],
            "native_pin": asdict(self.native_pin),
            "native_task_pin_sha256": self.native_task_pin_sha256,
            "runtime_sha256": self.runtime_sha256,
            "latent_steps": self.latent_steps,
            "limits": asdict(self.limits),
        }

    def to_record(self):
        return {**self._payload(), "manifest_sha256": self.manifest_sha256}

    @classmethod
    def from_record(cls, record):
        if type(record) is not dict or set(record) != {
            "schema", "corpus_revision", "corpus_frame_sha256", "corpus_journal_sha256",
            "source_versions", "source_spans", "native_pin", "native_task_pin_sha256",
            "runtime_sha256", "latent_steps", "limits", "manifest_sha256",
        }:
            raise ValueError("frozen-root manifest fields are incomplete or unknown")
        if len(_canonical(record)) > _MAX_MANIFEST_BYTES:
            raise ValueError("frozen-root manifest exceeds its byte limit")
        if record["schema"] != _SCHEMA:
            raise ValueError("frozen-root manifest schema is unsupported")
        pin_record = record["native_pin"]
        if type(pin_record) is not dict or set(pin_record) != {
            "workspace_id", "revision", "source_seal", "publication_seal",
        }:
            raise ValueError("frozen-root native child pin is missing or malformed")
        limits_record = record["limits"]
        if type(limits_record) is not dict or set(limits_record) != set(FrozenRootLimits.__dataclass_fields__):
            raise ValueError("frozen-root limits are missing or malformed")
        if type(record["source_versions"]) is not list or type(record["source_spans"]) is not list:
            raise ValueError("frozen-root source catalogue is malformed")
        try:
            manifest = cls(
                corpus_revision=record["corpus_revision"],
                corpus_frame_sha256=record["corpus_frame_sha256"],
                corpus_journal_sha256=record["corpus_journal_sha256"],
                source_versions=tuple(tuple(row) for row in record["source_versions"]),
                source_spans=tuple(SourceSpan(**row) for row in record["source_spans"]),
                native_pin=NativeWorkspacePin(**pin_record),
                native_task_pin_sha256=record["native_task_pin_sha256"],
                runtime_sha256=record["runtime_sha256"],
                latent_steps=record["latent_steps"],
                limits=FrozenRootLimits(**limits_record),
            )
        except (TypeError, ValueError) as error:
            raise ValueError("frozen-root manifest validation failed") from error
        if record["manifest_sha256"] != manifest.manifest_sha256:
            raise ValueError("frozen-root manifest digest differs")
        return manifest


@dataclass(frozen=True, slots=True)
class FrozenRootPrototypeView:
    manifest_sha256: str
    corpus: CorpusRevision
    task_world: TaskWorld
    native_memory: object
    native_task_pin: NativeTaskWorldPin


@dataclass(frozen=True, slots=True)
class FrozenRootPrototypeReceipt:
    status: str
    manifest_sha256: str | None
    refusal_stage: str | None
    reason: str | None
    corpus_receipt: object | None = None
    native_receipt: object | None = None
    observed_task_pin_sha256: str | None = None
    source_bytes_reserved: int = 0
    source_bytes_read: int = 0
    source_bytes_verified: int = 0


@dataclass(frozen=True, slots=True)
class FrozenRootPrototypeOpen:
    view: FrozenRootPrototypeView | None
    receipt: FrozenRootPrototypeReceipt


def freeze_root_manifest(corpus, corpus_frame_sha256, task_world, native_pin, native_memory, reader,
                         *, runtime_sha256, latent_steps, limits):
    """Freeze exact development children before revealing a task to a planner."""
    if (type(corpus) is not CorpusRevision or type(corpus.memory) is not CorpusBindingMemory
            or corpus.journal_sha256 is None):
        raise ValueError("frozen-root prototype requires one journaled corpus revision")
    require_digest(corpus_frame_sha256)
    if corpus_frame_sha256 != _frame_digest(corpus.memory).hex():
        raise ValueError("frozen-root frame digest differs from the corpus revision")
    if type(limits) is not FrozenRootLimits:
        raise ValueError("frozen-root prototype requires explicit read limits")
    if type(task_world) is not TaskWorld or task_world._memory is not corpus.memory:
        raise ValueError("frozen-root task world must use the exact corpus revision")
    if (task_world.pin.binding_revision != corpus.revision
            or task_world.pin.binding_journal_sha256 != corpus.journal_sha256):
        raise ValueError("frozen-root task pin differs from the corpus revision")
    if type(native_pin) is not NativeWorkspacePin or type(native_memory) is not NativeSourceMemory:
        raise ValueError("frozen-root prototype requires an exact native pin")
    if (native_memory._publication_seal != native_pin.publication_seal
            or native_memory.seal != native_pin.source_seal):
        raise ValueError("frozen-root native memory differs from its workspace pin")
    versions = tuple(sorted(task_world._tool.versions.items()))
    if dict(versions) != dict(corpus.memory.source_digests):
        raise ValueError("frozen-root source versions differ across task and corpus children")
    if set(native_memory._scope.manifest) != set(dict(versions)) or any(
        native_memory._scope.manifest[source].sha256 != digest for source, digest in versions
    ):
        raise ValueError("frozen-root source versions differ across task and native children")
    source_sizes = {
        source: task_world._tool._verified_source_size(source) for source, _ in versions
    }
    estimated_source_bytes = task_world.setup_source_bytes + sum(source_sizes.values())
    if estimated_source_bytes > limits.max_source_verification_bytes:
        raise ValueError("frozen-root source binding exceeds its aggregate verification allowance")
    native_task_pin = NativeTaskWorldPin.bind(
        task_world, reader, native_memory, memory_view="active", latent_steps=latent_steps,
        expected_runtime_sha256=runtime_sha256,
        max_source_verification_bytes=limits.max_source_verification_bytes,
    )
    return FrozenRootManifest(
        corpus_revision=corpus.revision,
        corpus_frame_sha256=corpus_frame_sha256,
        corpus_journal_sha256=corpus.journal_sha256,
        source_versions=versions,
        source_spans=tuple(task_world._spans),
        native_pin=native_pin,
        native_task_pin_sha256=native_task_pin._sha256,
        runtime_sha256=runtime_sha256,
        latent_steps=latent_steps,
        limits=limits,
    )


def open_frozen_root_prototype(manifest_record, *, corpus_path, corpus_empty, source_root,
                               native_workspace, reader):
    """Open all named children or return no view; never consult either child's latest head."""
    try:
        manifest = (manifest_record if type(manifest_record) is FrozenRootManifest
                    else FrozenRootManifest.from_record(manifest_record))
        if type(manifest_record) is FrozenRootManifest:
            manifest = FrozenRootManifest.from_record(manifest.to_record())
    except (TypeError, ValueError, RecursionError) as error:
        return FrozenRootPrototypeOpen(None, FrozenRootPrototypeReceipt(
            "refused_manifest", None, "manifest", str(error),
        ))

    corpus_receipt = native_receipt = None
    source_bytes_reserved = source_bytes_read = source_bytes_verified = 0
    verified_byte_counter = [0]
    stage = "corpus_preflight"
    try:
        if type(native_workspace) is not NativeWorkspace:
            raise ValueError("native workspace is unavailable")
        if type(corpus_empty) is not CorpusBindingMemory:
            raise ValueError("corpus child requires its exact empty frame")
        corpus_path = Path(corpus_path).resolve()
        if not corpus_path.is_file() or corpus_path.stat().st_size > manifest.limits.max_corpus_file_bytes:
            raise ValueError("corpus child is missing or exceeds its frozen byte allowance")
        if _frame_digest(corpus_empty).hex() != manifest.corpus_frame_sha256:
            raise ValueError("corpus child frame differs from the frozen manifest")
        source_root = Path(source_root).resolve()
        source_sizes = {}
        source_paths = {}
        for source, digest in manifest.source_versions:
            leaf = source_root / "leaves" / f"{digest}.txt"
            if not leaf.is_file() or not leaf.resolve().is_relative_to(source_root):
                raise ValueError("a frozen source child is missing or outside its store")
            size = leaf.stat().st_size
            if size > manifest.limits.max_source_verification_bytes:
                raise ValueError("a frozen source child exceeds its byte allowance")
            source_sizes[source] = size
            source_paths[source] = leaf
        versions = dict(manifest.source_versions)
        span_counts = {source: 0 for source in source_sizes}
        for span in manifest.source_spans:
            size = source_sizes.get(span.source_id)
            if (size is None or span.version_sha256 != versions[span.source_id]
                    or span.end_byte > size):
                raise ValueError("frozen span catalogue is outside its pinned source bytes")
            span_counts[span.source_id] += 1
        source_bytes_reserved = (
            2 * sum(source_sizes.values())
            + sum(source_sizes[source] * count for source, count in span_counts.items())
            + len(source_sizes)
        )
        if source_bytes_reserved > manifest.limits.max_source_verification_bytes:
            raise ValueError("frozen root exceeds its aggregate source-verification allowance")
        source_contents = {}
        for source, digest in manifest.source_versions:
            leaf = source_paths[source]
            expected_size = source_sizes[source]
            with leaf.open("rb") as handle:
                if fstat(handle.fileno()).st_size != expected_size:
                    raise ValueError("a frozen source child changed after size preflight")
                raw = handle.read(expected_size + 1)
                source_bytes_read += len(raw)
                if (len(raw) != expected_size or fstat(handle.fileno()).st_size != expected_size
                        or _sha256_bytes(raw).hexdigest() != digest):
                    raise ValueError("a frozen source child changed during bounded open")
                raw.decode("utf8")
            source_contents[source] = raw

        def record_verified_bytes(count):
            verified_byte_counter[0] += count

        corpus_open = JournaledCorpusWorkspace.open_snapshot_at(
            corpus_path, corpus_empty, manifest.corpus_revision,
            max_events=manifest.limits.max_corpus_events,
            max_payload_bytes=manifest.limits.max_corpus_payload_bytes,
            max_file_bytes=manifest.limits.max_corpus_file_bytes,
            expected_journal_sha256=manifest.corpus_journal_sha256,
        )
        corpus_receipt = corpus_open.receipt
        if (corpus_open.snapshot is None or corpus_receipt.status != "opened"
                or corpus_receipt.requested_revision != manifest.corpus_revision
                or corpus_receipt.frame_sha256 != manifest.corpus_frame_sha256
                or corpus_receipt.journal_sha256 != manifest.corpus_journal_sha256
                or corpus_open.snapshot.journal_sha256 != manifest.corpus_journal_sha256):
            raise ValueError("corpus child receipt differs from the frozen manifest")
        if dict(corpus_open.snapshot.memory.source_digests) != dict(manifest.source_versions):
            raise ValueError("corpus child source versions differ from the frozen manifest")

        stage = "native_open"
        native_open = native_workspace.attach_pinned_bounded_readonly(
            reader, manifest.native_pin,
            max_files=manifest.limits.max_native_files,
            max_read_bytes=manifest.limits.max_native_read_bytes,
            max_numeric_bytes=manifest.limits.max_native_numeric_bytes,
            max_logical_rows=manifest.limits.max_native_logical_rows,
            max_row_references=manifest.limits.max_native_row_references,
            max_history_rows=manifest.limits.max_native_history_rows,
            max_replay_units=manifest.limits.max_native_replay_units,
        )
        native_receipt = native_open.receipt
        if (native_open.memory is None or native_receipt.status != "opened"
                or native_receipt.pin != manifest.native_pin):
            raise ValueError("native child receipt differs from the frozen manifest")
        native_versions = {source: version.sha256 for source, version in native_open.memory._scope.manifest.items()}
        if native_versions != dict(manifest.source_versions):
            raise ValueError("native child source versions differ from the frozen manifest")

        stage = "task_binding"
        tool = VerifiedSourceTool._from_content(dict(manifest.source_versions), source_contents)
        task_world = TaskWorld(
            tool, manifest.source_spans, bindings=corpus_open.snapshot,
            source_bytes_observer=record_verified_bytes,
        )
        source_bytes_verified = verified_byte_counter[0]
        native_task_pin = NativeTaskWorldPin.bind(
            task_world, reader, native_open.memory, memory_view="active", latent_steps=manifest.latent_steps,
            expected_runtime_sha256=manifest.runtime_sha256,
            max_source_verification_bytes=manifest.limits.max_source_verification_bytes,
            source_bytes_observer=record_verified_bytes,
        )
        source_bytes_verified = verified_byte_counter[0]
        if source_bytes_verified != (
            task_world.setup_source_bytes + native_task_pin.to_record()["source_verification_bytes"]
        ):
            raise RuntimeError("source-byte accounting differs from the child task pin")
        if native_task_pin._sha256 != manifest.native_task_pin_sha256:
            raise ValueError("task/native child binding differs from the frozen manifest")
        view = FrozenRootPrototypeView(
            manifest.manifest_sha256, corpus_open.snapshot, task_world, native_open.memory, native_task_pin,
        )
    except (OSError, TypeError, ValueError, RuntimeError, sqlite3.Error) as error:
        source_bytes_verified = verified_byte_counter[0]
        return FrozenRootPrototypeOpen(None, FrozenRootPrototypeReceipt(
            f"refused_{stage}", manifest.manifest_sha256, stage, str(error),
            corpus_receipt=corpus_receipt, native_receipt=native_receipt,
            source_bytes_reserved=source_bytes_reserved, source_bytes_read=source_bytes_read,
            source_bytes_verified=source_bytes_verified,
        ))
    return FrozenRootPrototypeOpen(view, FrozenRootPrototypeReceipt(
        "opened", manifest.manifest_sha256, None, None,
        corpus_receipt=corpus_receipt, native_receipt=native_receipt,
        observed_task_pin_sha256=native_task_pin._sha256,
        source_bytes_reserved=source_bytes_reserved, source_bytes_read=source_bytes_read,
        source_bytes_verified=source_bytes_verified,
    ))
