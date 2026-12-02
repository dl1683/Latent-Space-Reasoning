"""Freeze a content-addressed JSONL corpus and verify returned source pointers."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import shutil
from typing import Any, Mapping, Sequence


class PointerIntegrityError(RuntimeError):
    """A source pointer could not be opened and verified against its frozen pin."""


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_path(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _canonical_json(value: Any) -> bytes:
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")


def _atomic_write(path: Path, data: bytes) -> None:
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("wb") as target:
        target.write(data)
        target.flush()
        os.fsync(target.fileno())
    os.replace(temporary, path)


class SourcePointerStore:
    """Immutable byte-addressed source rows, with per-open integrity checks.

    ``freeze`` accepts only the already selected corpus rows. It has no query or
    qrel parameter, so a caller can freeze this manifest before constructing a
    late query panel. Each audited result is read from the JSONL file, checked
    against both its record digest and the document ID, and counted in bytes.
    """

    SCHEMA = "atlas-source-pointer-store-v1"

    def __init__(
        self,
        directory: Path,
        document_ids: Sequence[str],
        entries: Mapping[str, Mapping[str, Any]],
        manifest: Mapping[str, Any],
        manifest_sha256: str,
    ) -> None:
        self.directory = directory
        self.corpus_path = directory / str(manifest["corpus_file"])
        self.document_ids = list(document_ids)
        self.entries = dict(entries)
        self.manifest = dict(manifest)
        self.manifest_sha256 = manifest_sha256
        self._row_by_id = {document_id: row for row, document_id in enumerate(self.document_ids)}

    @classmethod
    def freeze(
        cls,
        directory: Path,
        *,
        document_ids: Sequence[str],
        document_texts: Sequence[str],
        dataset_id: str,
        dataset_revision: str,
        source_file_name: str,
        source_file_sha256: str,
        source_file_bytes: int,
        corpus_selection: str,
    ) -> "SourcePointerStore":
        if len(document_ids) != len(document_texts) or not document_ids:
            raise ValueError("source pointer rows need aligned, nonempty IDs and texts")
        if len(set(document_ids)) != len(document_ids):
            raise ValueError("source pointer IDs must be unique")
        directory.mkdir(parents=True, exist_ok=True)
        corpus_name = "corpus.jsonl"
        corpus_path = directory / corpus_name
        temporary_path = directory / (corpus_name + ".tmp")
        entries: dict[str, dict[str, Any]] = {}
        corpus_digest = hashlib.sha256()
        offset = 0
        with temporary_path.open("wb") as target:
            for document_id, text in zip(document_ids, document_texts):
                text_bytes = text.encode("utf-8")
                if _sha256(text_bytes) != document_id:
                    raise ValueError(f"document ID does not hash its UTF-8 text: {document_id}")
                record = _canonical_json({"document_id": document_id, "text": text}) + b"\n"
                target.write(record)
                corpus_digest.update(record)
                entries[document_id] = {
                    "row": len(entries),
                    "offset": offset,
                    "length": len(record),
                    "record_sha256": _sha256(record),
                    "text_sha256": document_id,
                }
                offset += len(record)
            target.flush()
            os.fsync(target.fileno())
        os.replace(temporary_path, corpus_path)

        index_payload = _canonical_json({
            "schema": cls.SCHEMA + ".index",
            "entries": entries,
        }) + b"\n"
        index_name = "pointer_index.json"
        _atomic_write(directory / index_name, index_payload)
        manifest = {
            "schema": cls.SCHEMA,
            "dataset_id": dataset_id,
            "dataset_revision": dataset_revision,
            "source_file_name": source_file_name,
            "source_file_sha256": source_file_sha256,
            "source_file_bytes": int(source_file_bytes),
            "corpus_selection": corpus_selection,
            "selection_is_query_panel_independent": True,
            "document_identity": "sha256(UTF-8 title + newline + paragraph_text)",
            "document_count": len(document_ids),
            "document_order_sha256": _sha256("\n".join(document_ids).encode("utf-8")),
            "corpus_file": corpus_name,
            "corpus_file_sha256": corpus_digest.hexdigest(),
            "corpus_file_bytes": offset,
            "pointer_index_file": index_name,
            "pointer_index_sha256": _sha256(index_payload),
            "pointer_index_bytes": len(index_payload),
        }
        manifest_payload = _canonical_json(manifest) + b"\n"
        _atomic_write(directory / "source_manifest.json", manifest_payload)
        return cls.load(directory)

    @classmethod
    def load(cls, directory: Path) -> "SourcePointerStore":
        manifest_path = directory / "source_manifest.json"
        index_path = directory / "pointer_index.json"
        try:
            manifest_payload = manifest_path.read_bytes()
            manifest = json.loads(manifest_payload.decode("utf-8"))
            index_payload = index_path.read_bytes()
            index = json.loads(index_payload.decode("utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise PointerIntegrityError("frozen source manifest or pointer index cannot be read") from exc
        if manifest.get("schema") != cls.SCHEMA:
            raise PointerIntegrityError("frozen source manifest schema changed")
        if _sha256(index_payload) != manifest.get("pointer_index_sha256"):
            raise PointerIntegrityError("frozen pointer index hash mismatch")
        if len(index_payload) != int(manifest.get("pointer_index_bytes", -1)):
            raise PointerIntegrityError("frozen pointer index byte count changed")
        if index.get("schema") != cls.SCHEMA + ".index":
            raise PointerIntegrityError("frozen pointer index schema changed")
        entries = index.get("entries")
        if not isinstance(entries, dict) or len(entries) != int(manifest.get("document_count", -1)):
            raise PointerIntegrityError("frozen pointer index row count changed")
        document_ids_by_row: list[str | None] = [None] * len(entries)
        for document_id, entry in entries.items():
            row = int(entry.get("row", -1))
            if row < 0 or row >= len(document_ids_by_row) or document_ids_by_row[row] is not None:
                raise PointerIntegrityError("frozen pointer index has invalid row positions")
            document_ids_by_row[row] = str(document_id)
        if any(document_id is None for document_id in document_ids_by_row):
            raise PointerIntegrityError("frozen pointer index has missing row positions")
        document_ids = [str(value) for value in document_ids_by_row]
        if _sha256("\n".join(document_ids).encode("utf-8")) != manifest.get("document_order_sha256"):
            raise PointerIntegrityError("frozen document order digest changed")
        corpus_path = directory / str(manifest.get("corpus_file", ""))
        if not corpus_path.is_file() or corpus_path.stat().st_size != int(manifest.get("corpus_file_bytes", -1)):
            raise PointerIntegrityError("frozen corpus file is absent or has a changed byte count")
        return cls(
            directory,
            document_ids,
            entries,
            manifest,
            _sha256(manifest_payload),
        )

    def freeze_arm_sources(self, arm_names: Sequence[str]) -> dict[str, Path]:
        """Create and hash a distinct immutable corpus file for each benchmark arm."""
        result: dict[str, Path] = {}
        expected_sha256 = str(self.manifest["corpus_file_sha256"])
        expected_bytes = int(self.manifest["corpus_file_bytes"])
        for arm_name in arm_names:
            if not arm_name or any(character not in "abcdefghijklmnopqrstuvwxyz0123456789_-" for character in arm_name):
                raise ValueError(f"arm name is not a safe path component: {arm_name!r}")
            arm_directory = self.directory / "arm_sources" / arm_name
            arm_directory.mkdir(parents=True, exist_ok=True)
            target = arm_directory / "corpus.jsonl"
            valid_copy = target.is_file() and target.stat().st_size == expected_bytes
            if valid_copy:
                valid_copy = _sha256_path(target) == expected_sha256
            if not valid_copy:
                shutil.copyfile(self.corpus_path, target)
                valid_copy = target.stat().st_size == expected_bytes and _sha256_path(target) == expected_sha256
            if not valid_copy:
                raise PointerIntegrityError(f"arm corpus file did not match the frozen source manifest: {arm_name}")
            arm_manifest = {
                "schema": self.SCHEMA + ".arm-source",
                "arm": arm_name,
                "source_manifest_sha256": self.manifest_sha256,
                "corpus_file": target.name,
                "corpus_file_bytes": expected_bytes,
                "corpus_file_sha256": expected_sha256,
            }
            _atomic_write(
                arm_directory / "arm_source_manifest.json",
                _canonical_json(arm_manifest) + b"\n",
            )
            result[arm_name] = target
        return result

    def open_row(self, row: int, ledger: Any, *, source_id: str = "corpus") -> dict[str, Any] | None:
        """Open a frozen row through an OpenLedger and return only doubly verified content."""
        if row < 0 or row >= len(self.document_ids):
            ledger.open("missing", -1, 0, "")
            return None
        document_id = self.document_ids[row]
        entry = self.entries[document_id]
        start = int(entry["offset"])
        end = start + int(entry["length"])
        payload = ledger.open(source_id, start, end, str(entry["record_sha256"]))
        if payload is None:
            return None
        try:
            record = json.loads(payload.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            ledger.verified -= 1
            ledger.rejected += 1
            return None
        text = record.get("text")
        if (
            record.get("document_id") != document_id
            or not isinstance(text, str)
            or _sha256(text.encode("utf-8")) != str(entry["text_sha256"])
        ):
            ledger.verified -= 1
            ledger.rejected += 1
            return None
        return {"document_id": document_id, "text": text, "record_bytes": len(payload)}

    def audit_arm(
        self,
        selected_by_query: Mapping[str, Sequence[int]],
        *,
        query_ids: Sequence[str],
        top_k: int,
    ) -> dict[str, Any]:
        if set(selected_by_query) != set(query_ids):
            raise PointerIntegrityError("an arm omitted or added query IDs")
        verified: set[str] = set()
        unique_bytes = 0
        read_bytes = 0
        open_events = 0
        with self.corpus_path.open("rb") as source:
            for query_id in query_ids:
                rows = [int(row) for row in selected_by_query[query_id]]
                if len(rows) != top_k or len(set(rows)) != top_k:
                    raise PointerIntegrityError(
                        f"query {query_id} did not return {top_k} distinct source pointers"
                    )
                for row in rows:
                    if row < 0 or row >= len(self.document_ids):
                        raise PointerIntegrityError(f"row pointer is outside the frozen corpus: {row}")
                    document_id = self.document_ids[row]
                    entry = self.entries.get(document_id)
                    if entry is None or int(entry["row"]) != row:
                        raise PointerIntegrityError(f"pointer index row changed for {document_id}")
                    source.seek(int(entry["offset"]))
                    payload = source.read(int(entry["length"]))
                    open_events += 1
                    read_bytes += len(payload)
                    if len(payload) != int(entry["length"]):
                        raise PointerIntegrityError(f"short read for source pointer {document_id}")
                    if _sha256(payload) != entry["record_sha256"]:
                        raise PointerIntegrityError(f"record hash mismatch for source pointer {document_id}")
                    try:
                        record = json.loads(payload.decode("utf-8"))
                    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                        raise PointerIntegrityError(f"invalid source record for {document_id}") from exc
                    if record.get("document_id") != document_id:
                        raise PointerIntegrityError(f"record ID mismatch for source pointer {document_id}")
                    if _sha256(str(record.get("text", "")).encode("utf-8")) != entry["text_sha256"]:
                        raise PointerIntegrityError(f"text hash mismatch for source pointer {document_id}")
                    if document_id not in verified:
                        verified.add(document_id)
                        unique_bytes += int(entry["length"])
        return {
            "queries": len(query_ids),
            "top_k_per_query": top_k,
            "verified_pointer_dereference_events": open_events,
            "unique_verified_source_records": len(verified),
            "unique_verified_source_ids_sha256": _sha256(
                "\n".join(sorted(verified)).encode("utf-8")
            ),
            "bytes_returned_by_record_reads": read_bytes,
            "bytes_for_unique_verified_records": unique_bytes,
            "os_file_open_count": 1,
            "record_sha256_checks": open_events,
            "hash_failures": 0,
            "failed_hashes_reject_arm_output": True,
            "read_accounting_note": (
                "bytes count data returned by file reads; operating-system page-cache state is not measured"
            ),
        }
