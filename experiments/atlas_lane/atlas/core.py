"""Atlas Library v1: persistent latent whole-corpus orientation map with versioned CAS updates.

Public contract:
- build(source, out_dir, ...) -> persistent latent Atlas on disk, versioned with source pins;
- map(query, k_regions=5, ...) -> natural-language OrientationMap + structured RegionRecords + absence detection;
- open(pointer, ...) -> exact text, cryptographically verified against the pinned source;
- update(add=..., remove=...) -> versioned latent update with expected-parent CAS and withdrawal ledger.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from contextlib import closing
from dataclasses import asdict, dataclass
import json
import os
from pathlib import Path
import re
import secrets
import shutil
import sqlite3
import sys
from time import monotonic
from typing import Any, Callable, Iterable, Sequence

import numpy as np

from .encoders import BaseEncoder, ENCODER_SPECS, l2_normalize_np, make_encoder
from .envelopes import (
    DocumentEnvelope,
    ICICI_ROOT,
    build_envelope_for_doc,
    clean_whitespace,
    detect_obsoleted_rfcs,
    load_icici_catalog,
)
from .hierarchy import (
    CHUNK_SIZE,
    LatentHierarchy,
    SegmentedVectorBank,
    build_hierarchy,
    incremental_update_hierarchy,
)
from .safety import (
    allowed_path,
    allowed_title,
    atomic_write_bytes,
    atomic_write_json,
    bytes_sha256,
    canonical_json_bytes,
    check_ram_guard,
    check_text_safe,
    checked_path,
    file_sha256,
    is_link,
    json_sha256,
    read_json,
    read_jsonl,
    utc_now,
)
from .summarize import render_summary

SCHEMA_VERSION = 1
ENC_FULL_ROOT = Path("C:/Users/devan/lsr_atlas_data/enc_full")
PRECOMPUTE_MANIFEST = Path(__file__).resolve().parents[1] / "precompute" / "MANIFEST.json"

# Match bench/schema.py sentence/line segmentation boundary exactly.
_UNIT_BOUNDARY = re.compile(
    r"\r\n?|\n|(?<=[.!?。！？])(?:(?<=。)|(?<=！)|(?<=？)|[ \t]+(?=[A-Z0-9“\"(]))"
)
_SUPPORTED_DIR_EXTS = {
    ".txt", ".md", ".rst", ".py", ".json", ".yaml", ".yml", ".toml",
    ".sh", ".ps1", ".js", ".ts", ".c", ".cpp", ".h", ".rs", ".go", ".sql",
}
_YEAR_RE = re.compile(r"\b(19\d{2}|20[0-3]\d)\b")
_ASPECT_SPLIT_RE = re.compile(
    r"[?;,]+|\b(?:and|or|versus|vs\.?|under|after|before|regarding|including|without|while|whereas)\b",
    re.I,
)
_CODE_TOKEN_RE = re.compile(
    r"\b(?:RFC\s*\d{3,5}|(?:RBI|SEBI|MCB|INC)[-/][A-Z0-9./-]+|[A-Za-z_][A-Za-z0-9_]*\.[A-Za-z_][A-Za-z0-9_]*|--[a-z0-9-]+)\b"
)
_STOPWORDS = {
    "the", "a", "an", "of", "to", "in", "on", "for", "by", "at", "from", "with", "is", "are",
    "was", "were", "be", "been", "being", "what", "which", "who", "whom", "whose", "where",
    "when", "why", "how", "does", "do", "did", "can", "could", "should", "would", "must",
    "may", "might", "that", "this", "these", "those", "there", "their", "its", "any", "all",
    "about", "into", "over", "each", "other", "if", "then", "than", "not", "no", "has", "have",
}
_POINTER_URI_RE = re.compile(r"^atlas://([^/@]+)@([0-9a-fA-F]+)/(.+?)(?:#(\d+)[–-](\d+))?$")
_POINTER_SHORT_RE = re.compile(r"^(.+?)@(\d+)[–-](\d+)$")


class AtlasError(RuntimeError):
    """Base error for Atlas Library v1."""


class StalePinError(AtlasError):
    """Raised when an update fails expected-parent CAS."""


class UnavailablePointerError(LookupError):
    """Raised when a requested pointer is missing, excluded, or withdrawn at the requested pin."""


class IntegrityError(AtlasError):
    """Raised when persisted artifacts or source bytes fail cryptographic verification."""


@dataclass(frozen=True)
class OpenedSpan:
    pointer: str
    doc_id: str
    title: str
    doc_type: str
    date: str
    status: str
    ref_no: str
    source: str
    start_byte: int
    end_byte: int
    text: str
    doc_sha256: str
    span_sha256: str
    version_pin: str
    generation: int
    bytes_verified: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class RegionRecord:
    region_id: str
    parent_region_id: str
    rank: int
    score: float
    label: str
    coarse_label: str
    counts: dict[str, int]
    descriptors: dict[str, float]
    types: dict[str, int]
    date_range: dict[str, Any]
    statuses: dict[str, int]
    titles: list[str]
    representatives: list[dict[str, Any]]
    pointers: list[str]
    sibling_regions: list[dict[str, Any]]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class AbsenceReport:
    coverage_tier: str
    alignment_z: float
    best_unit_cos: float
    corpus_bg_p95: float
    absent_aspects: list[dict[str, Any]]
    outside_top_regions: list[dict[str, Any]]
    temporal_gaps: list[str]
    authority_gaps: list[str]
    withdrawn_nearby: list[dict[str, Any]]
    notes: list[str]
    epistemic_status: str = "OPEN_UNCALIBRATED"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class OrientationMap:
    query: str
    corpus_id: str
    version_pin: str
    generation: int
    encoder: str
    bank: str
    scan_mode: str
    text: str
    summary: str
    regions: list[RegionRecord]
    absence: AbsenceReport
    stats: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "query": self.query,
            "corpus_id": self.corpus_id,
            "version_pin": self.version_pin,
            "generation": self.generation,
            "encoder": self.encoder,
            "bank": self.bank,
            "scan_mode": self.scan_mode,
            "text": self.text,
            "summary": self.summary,
            "regions": [r.to_dict() for r in self.regions],
            "absence": self.absence.to_dict(),
            "stats": dict(self.stats),
        }

    def to_json(self, *, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False, indent=indent, allow_nan=False)


def _segment_text(text: str, turn_spans: Sequence[tuple[int, int]] = ()) -> list[tuple[int, int, int, int]]:
    """Return list of (char_start, char_end, byte_start, byte_end) spans matching bench/schema.py."""
    if turn_spans:
        ranges = list(turn_spans)
    else:
        cuts = list(_UNIT_BOUNDARY.finditer(text))
        ranges = list(zip([0, *(m.end() for m in cuts)], [*(m.start() for m in cuts), len(text)]))
    spans: list[tuple[int, int, int, int]] = []
    cursor_char = 0
    cursor_byte = 0
    for left, right in ranges:
        body = text[left:right]
        start = left + len(body) - len(body.lstrip())
        end = left + len(body.rstrip())
        if start < end and any(c.isalnum() for c in text[start:end]):
            if start < cursor_char:
                start_byte = len(text[:start].encode("utf-8"))
            else:
                cursor_byte += len(text[cursor_char:start].encode("utf-8"))
                start_byte = cursor_byte
            raw = text[start:end].encode("utf-8")
            end_byte = start_byte + len(raw)
            cursor_char = end
            cursor_byte = end_byte
            spans.append((start, end, start_byte, end_byte))
    return spans


def _authority_gap_messages(raw_regions):
    """Report sampled lifecycle markers without inferring missing successors."""
    messages = []
    for rr in raw_regions:
        lifecycle_mentions = sorted(
            status for status, count in rr["statuses"].items()
            if count > 0 and re.search(r"\b(?:withdrawn|superseded|rescinded|repealed)\b", status.casefold())
        )
        if lifecycle_mentions:
            labels = ", ".join(lifecycle_mentions)
            messages.append(
                f"Region {rr['region_id']} sampled envelope statuses mention lifecycle changes ({labels}). "
                "Verify exact authority and applicability; this is not a finding about replacement availability."
            )
    return messages


def _extract_query_aspects(query: str, max_aspects: int = 5) -> list[str]:
    """Deterministically decompose a natural-language query into salient aspect phrases."""
    q_clean = clean_whitespace(query, 400)
    if not q_clean:
        return []
    q_norm = q_clean.casefold()
    candidates: list[str] = []
    seen: set[str] = {q_norm}

    # 1. Clause/conjunction splits.
    for part in _ASPECT_SPLIT_RE.split(q_clean):
        phrase = clean_whitespace(part.strip(" \t\r\n\"'()[]{}:.-"), 120)
        words = [w for w in re.findall(r"[A-Za-z0-9_./-]+", phrase.casefold()) if w not in _STOPWORDS and len(w) >= 2]
        if len(words) >= 2 and phrase.casefold() not in seen:
            seen.add(phrase.casefold())
            candidates.append(phrase)

    # 2. Explicit structured identifiers / RFC / circular / flag codes not yet isolated.
    for m in _CODE_TOKEN_RE.finditer(q_clean):
        tok = clean_whitespace(m.group(0), 64)
        if tok.casefold() not in seen and len(tok) >= 4:
            seen.add(tok.casefold())
            candidates.append(tok)

    return candidates[:max_aspects]


def _init_db(db_path: Path) -> None:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(str(db_path), timeout=30)) as conn, conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS version (
                pin TEXT PRIMARY KEY,
                generation INTEGER UNIQUE NOT NULL,
                parent_pin TEXT,
                created_utc TEXT NOT NULL,
                event TEXT NOT NULL,
                manifest_json BLOB NOT NULL
            );
            CREATE TABLE IF NOT EXISTS head (
                singleton INTEGER PRIMARY KEY CHECK (singleton = 1),
                pin TEXT
            );
            INSERT OR IGNORE INTO head(singleton, pin) VALUES (1, NULL);
            """
        )


def _connect_db(db_path: Path, *, write: bool = False) -> sqlite3.Connection:
    mode = "rw" if write else "ro"
    return sqlite3.connect(f"{db_path.resolve().as_uri()}?mode={mode}", uri=True, timeout=30)


def _commit_manifest(db_path: Path, expected_parent: str | None, event: str, manifest: dict[str, Any]) -> str:
    """Commit an immutable version manifest with expected-parent CAS inside BEGIN IMMEDIATE."""
    payload = canonical_json_bytes(manifest)
    pin = bytes_sha256(payload)
    with closing(_connect_db(db_path, write=True)) as conn:
        conn.isolation_level = None
        conn.execute("BEGIN IMMEDIATE")
        try:
            cur_head = conn.execute("SELECT pin FROM head WHERE singleton = 1").fetchone()[0]
            if cur_head != expected_parent:
                raise StalePinError(
                    f"CAS mismatch: expected parent pin {expected_parent!r}, live head is {cur_head!r}"
                )
            gen = int(manifest["generation"])
            conn.execute(
                "INSERT INTO version(pin, generation, parent_pin, created_utc, event, manifest_json) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (pin, gen, expected_parent, manifest["created_utc"], event, payload),
            )
            conn.execute("UPDATE head SET pin = ? WHERE singleton = 1", (pin,))
            conn.execute("COMMIT")
        except Exception:
            conn.execute("ROLLBACK")
            raise
    return pin


def _read_manifest(db_path: Path, pin: str | None = None) -> tuple[str, dict[str, Any]]:
    with closing(_connect_db(db_path, write=False)) as conn:
        if pin is None:
            row = conn.execute("SELECT pin FROM head WHERE singleton = 1").fetchone()
            if row is None or row[0] is None:
                raise IntegrityError(f"Atlas at {db_path} has no committed head version")
            resolved_pin = str(row[0])
            vrow = conn.execute("SELECT manifest_json FROM version WHERE pin = ?", (resolved_pin,)).fetchone()
        else:
            vrow = conn.execute("SELECT pin, manifest_json FROM version WHERE pin = ?", (pin,)).fetchone()
            if vrow is not None:
                resolved_pin, payload_row = str(vrow[0]), vrow[1]
                vrow = (payload_row,)
            elif len(pin) >= 8 and re.fullmatch(r"[0-9a-fA-F]+", pin):
                matches = conn.execute(
                    "SELECT pin, manifest_json FROM version WHERE pin LIKE ?", (pin.lower() + "%",)
                ).fetchall()
                if len(matches) == 1:
                    resolved_pin, payload_row = str(matches[0][0]), matches[0][1]
                    vrow = (payload_row,)
                elif len(matches) > 1:
                    raise ValueError(f"Ambiguous version pin prefix {pin!r} ({len(matches)} matches)")
                else:
                    resolved_pin = pin
                    vrow = None
            else:
                resolved_pin = pin
                vrow = None
        if vrow is None:
            raise LookupError(f"Unknown atlas version pin: {pin}")
        payload = bytes(vrow[0])
        if bytes_sha256(payload) != resolved_pin:
            raise IntegrityError(f"Version manifest SHA-256 mismatch for pin {resolved_pin}")
        return resolved_pin, json.loads(payload.decode("utf-8"))


def _resolve_segment_path(atlas_dir: Path, raw_path: str) -> Path:
    p = Path(raw_path)
    return p if p.is_absolute() else (atlas_dir / p)


def _store_rel_or_abs(atlas_dir: Path, path: Path) -> str:
    resolved = path.resolve()
    root = atlas_dir.resolve()
    if resolved.is_relative_to(root):
        return resolved.relative_to(root).as_posix()
    return str(resolved)


def _detect_corpus_kind(corpus_id: str, source_hint: str = "") -> str:
    low = f"{corpus_id} {source_hint}".casefold()
    if "dolphin" in low:
        return "dolphin"
    if "icici" in low:
        return "icici"
    if "musique" in low:
        return "musique"
    if "rfc" in low:
        return "rfc"
    if "code" in low or "repo" in low:
        return "code"
    return "generic"


def _normalize_doc_inputs(
    items: Iterable[Any],
    *,
    corpus_kind: str,
) -> list[dict[str, Any]]:
    """Normalize Documents, file Paths, or dicts into uniform safe raw doc records."""
    raw_docs: list[dict[str, Any]] = []
    for item in items:
        if isinstance(item, (str, Path)):
            p = checked_path(Path(item), must_exist=True)
            text = p.read_bytes().decode("utf-8-sig")
            if not text.strip():
                continue
            check_text_safe(text, label=str(p))
            if not allowed_title(p.stem):
                raise ValueError(f"Excluded document title: {p.stem}")
            raw_docs.append(
                {
                    "doc_id": p.name,
                    "title": p.stem,
                    "text": text,
                    "source": str(p),
                    "turn_spans": (),
                }
            )
        elif isinstance(item, dict):
            doc_id = str(item.get("doc_id") or item.get("id") or "").strip()
            text = str(item.get("text") or "")
            title = str(item.get("title") or doc_id)
            if not doc_id or not text.strip():
                raise ValueError("Added document dict requires non-empty 'doc_id'/'id' and 'text'")
            if not allowed_title(title) or not allowed_path(Path(doc_id)):
                raise ValueError(f"Excluded document id or title: {doc_id}")
            check_text_safe(text, label=doc_id)
            raw_docs.append(
                {
                    "doc_id": doc_id,
                    "title": title,
                    "text": text,
                    "source": str(item.get("source") or doc_id),
                    "doc_type": str(item.get("doc_type") or item.get("type") or ""),
                    "date": str(item.get("date") or ""),
                    "status": str(item.get("status") or ""),
                    "ref_no": str(item.get("ref_no") or ""),
                    "turn_spans": tuple(item.get("turn_spans") or ()),
                }
            )
        elif hasattr(item, "id") and hasattr(item, "text"):
            doc_id = str(item.id)
            text = str(item.text)
            title = str(getattr(item, "title", "") or doc_id)
            source = str(getattr(item, "source", "") or doc_id)
            if not text.strip():
                continue
            if not allowed_title(title) or not allowed_path(Path(doc_id)):
                raise ValueError(f"Excluded document id or title: {doc_id}")
            check_text_safe(text, label=doc_id)
            raw_docs.append(
                {
                    "doc_id": doc_id,
                    "title": title,
                    "text": text,
                    "source": source,
                    "turn_spans": tuple(getattr(item, "turn_spans", ()) or ()),
                }
            )
        else:
            raise TypeError(f"Unsupported document item type: {type(item).__name__}")
    return raw_docs


def _load_source_directory(directory: Path, *, rfc_pin: str | None = None) -> tuple[str, str, list[dict[str, Any]]]:
    """Load documents from a corpus_dir (RFC SOURCES.json, publications.sqlite3, or arbitrary directory)."""
    directory = checked_path(directory, must_exist=True)

    # Case 1: RFC publications.sqlite3 file or directory containing it (when rfc_pin is specified or no SOURCES.json).
    sqlite_file = directory if directory.is_file() and directory.suffix == ".sqlite3" else (directory / "publications.sqlite3")
    if sqlite_file.is_file() and (directory.is_file() or rfc_pin is not None or not (directory / "SOURCES.json").is_file()):
        with closing(sqlite3.connect(f"{sqlite_file.resolve().as_uri()}?mode=ro", uri=True)) as conn:
            if rfc_pin is None:
                pin = conn.execute("SELECT pin FROM head WHERE singleton = 1").fetchone()[0]
            else:
                # Allow label lookup via receipt.json next to publications.sqlite3, or raw hex pin.
                pin = rfc_pin
                receipt_path = sqlite_file.parent / "receipt.json"
                if receipt_path.is_file():
                    receipt = read_json(receipt_path)
                    by_label = {row["label"]: row["pin"] for row in receipt.get("pins", [])}
                    pin = by_label.get(rfc_pin, rfc_pin)
            payload_bytes = conn.execute("SELECT payload FROM publication WHERE pin = ?", (pin,)).fetchone()[0]
            if bytes_sha256(payload_bytes) != pin:
                raise IntegrityError(f"RFC publication pin digest mismatch: {pin}")
            pub = json.loads(payload_bytes)
            docs: list[dict[str, Any]] = []
            for source_id, meta in sorted(pub["active"].items()):
                body = conn.execute("SELECT body FROM object WHERE sha = ?", (meta["sha256"],)).fetchone()[0]
                if bytes_sha256(body) != meta["sha256"]:
                    raise IntegrityError(f"RFC archive digest mismatch for {source_id}")
                text = body.decode("utf-8")
                check_text_safe(text, label=source_id)
                docs.append(
                    {
                        "doc_id": source_id,
                        "title": meta["source"],
                        "text": text,
                        "source": f"{sqlite_file.name}@{pin[:12]}#{source_id}",
                        "turn_spans": (),
                    }
                )
        label_suffix = f"_{rfc_pin}" if rfc_pin else ""
        return f"rfc_{sqlite_file.parent.name}{label_suffix}", "rfc", docs

    # Case 2: RFC SOURCES.json directory.
    sources_json = directory / "SOURCES.json"
    if sources_json.is_file():
        manifest = read_json(sources_json)
        docs = []
        for key, meta in sorted(manifest.items()):
            path = checked_path(directory / f"{key}.txt", directory, must_exist=True)
            raw = path.read_bytes()
            if bytes_sha256(raw) != meta["sha256"] or len(raw) != int(meta["bytes"]):
                raise IntegrityError(f"RFC source hash mismatch for {key}")
            text = raw.decode("utf-8")
            check_text_safe(text, label=key)
            docs.append(
                {
                    "doc_id": key,
                    "title": meta["source"],
                    "text": text,
                    "source": path.relative_to(directory).as_posix(),
                    "turn_spans": (),
                }
            )
        return f"rfc_{directory.name}", "rfc", docs

    # Case 3: Generic corpus directory walk.
    docs = []
    for root_str, dirs, files in os.walk(directory, followlinks=False):
        parent = Path(root_str)
        dirs[:] = sorted(d for d in dirs if allowed_path(parent / d) and not is_link(parent / d))
        for name in sorted(files):
            p = parent / name
            if p.suffix.casefold() not in _SUPPORTED_DIR_EXTS:
                continue
            if not allowed_path(p) or is_link(p):
                continue
            try:
                resolved = checked_path(p, directory, must_exist=True)
                text = resolved.read_bytes().decode("utf-8-sig")
            except (ValueError, UnicodeError, OSError):
                continue
            if not text.strip() or not allowed_title(resolved.stem):
                continue
            try:
                check_text_safe(text, label=str(resolved))
            except ValueError:
                continue
            rel = resolved.relative_to(directory).as_posix()
            docs.append(
                {
                    "doc_id": rel,
                    "title": resolved.stem,
                    "text": text,
                    "source": rel,
                    "turn_spans": (),
                }
            )
    if not docs:
        raise ValueError(f"No admissible text documents found in {directory}")
    corpus_kind = _detect_corpus_kind(directory.name, str(directory))
    return directory.name, corpus_kind, docs


def _stage_and_encode_segment(
    seg_dir: Path,
    raw_docs: list[dict[str, Any]],
    *,
    corpus_kind: str,
    encoder: BaseEncoder,
    encode_late: bool,
    start_doc_idx: int,
    start_unit_idx: int,
    source_bank_name: str,
    obsoleted_rfcs: set[str],
) -> tuple[dict[str, Any], list[DocumentEnvelope], np.ndarray, np.ndarray, np.ndarray]:
    """Write immutable segment (docs.bin, unit_index.npz, vectors.npy[, late_vectors.npy])."""
    seg_dir.mkdir(parents=True, exist_ok=True)
    docs_bin_path = seg_dir / "docs.bin"
    unit_index_path = seg_dir / "unit_index.npz"
    vectors_path = seg_dir / "vectors.npy"
    late_path = seg_dir / "late_vectors.npy"

    envelopes: list[DocumentEnvelope] = []
    u_doc_idx: list[int] = []
    u_start_byte: list[int] = []
    u_end_byte: list[int] = []
    unit_texts: list[str] = []
    doc_late_inputs: list[tuple[str, list[tuple[int, int]]]] = []

    blob_chunks: list[bytes] = []
    blob_pos = 0
    doc_idx = start_doc_idx
    unit_idx = start_unit_idx

    for row in raw_docs:
        text = row["text"]
        spans = _segment_text(text, row.get("turn_spans") or ())
        if not spans:
            continue
        doc_bytes = text.encode("utf-8")
        doc_sha = bytes_sha256(doc_bytes)
        b_start = blob_pos
        b_end = b_start + len(doc_bytes)
        blob_chunks.append(doc_bytes)
        blob_pos = b_end

        u_start = unit_idx
        char_spans: list[tuple[int, int]] = []
        for cs, ce, bs, be in spans:
            if doc_bytes[bs:be] != text[cs:ce].encode("utf-8"):
                raise IntegrityError(f"Span UTF-8 offset mismatch in {row['doc_id']}")
            u_doc_idx.append(doc_idx)
            u_start_byte.append(bs)
            u_end_byte.append(be)
            unit_texts.append(text[cs:ce])
            char_spans.append((cs, ce))
            unit_idx += 1
        u_end = unit_idx
        doc_late_inputs.append((text, char_spans))

        env = build_envelope_for_doc(
            corpus_kind=corpus_kind,
            doc_idx=doc_idx,
            doc_id=row["doc_id"],
            title=row.get("title", row["doc_id"]),
            source=row.get("source", row["doc_id"]),
            sha256_hex=doc_sha,
            n_bytes=len(doc_bytes),
            unit_start=u_start,
            unit_end=u_end,
            blob_start=b_start,
            blob_end=b_end,
            text_head=text[:4096],
            explicit_type=row.get("doc_type", ""),
            explicit_date=row.get("date", ""),
            explicit_status=row.get("status", ""),
            explicit_ref_no=row.get("ref_no", ""),
            obsoleted_rfcs=obsoleted_rfcs,
            source_bank=source_bank_name,
        )
        envelopes.append(env)
        doc_idx += 1

    if not envelopes:
        raise ValueError("No non-empty units produced from supplied documents")

    docs_bin_bytes = b"".join(blob_chunks)
    atomic_write_bytes(docs_bin_path, docs_bin_bytes)

    arr_doc_idx = np.asarray(u_doc_idx, dtype=np.int32)
    arr_start_byte = np.asarray(u_start_byte, dtype=np.int32)
    arr_end_byte = np.asarray(u_end_byte, dtype=np.int32)
    np.savez(
        unit_index_path,
        doc_idx=arr_doc_idx,
        start_byte=arr_start_byte,
        end_byte=arr_end_byte,
    )

    vecs = encoder.encode_units(unit_texts).astype(np.float16)
    if vecs.shape != (len(unit_texts), encoder.dim) or not np.isfinite(vecs).all():
        raise IntegrityError("Encoder returned non-finite or malformed vectors")
    np.save(vectors_path, vecs)

    seg_meta: dict[str, Any] = {
        "name": source_bank_name,
        "docs_bin_path": str(docs_bin_path),
        "docs_bin_sha256": bytes_sha256(docs_bin_bytes),
        "unit_index_path": str(unit_index_path),
        "unit_index_sha256": file_sha256(unit_index_path),
        "vectors_path": str(vectors_path),
        "vectors_sha256": file_sha256(vectors_path),
        "late_vectors_path": None,
        "late_vectors_sha256": None,
        "doc_offset": start_doc_idx,
        "doc_count": len(envelopes),
        "unit_offset": start_unit_idx,
        "unit_count": len(unit_texts),
    }

    if encode_late:
        late_blocks = [encoder.encode_late_document(t, sp) for t, sp in doc_late_inputs]
        late_vecs = np.concatenate(late_blocks, axis=0).astype(np.float16)
        np.save(late_path, late_vecs)
        seg_meta["late_vectors_path"] = str(late_path)
        seg_meta["late_vectors_sha256"] = file_sha256(late_path)

    return seg_meta, envelopes, arr_doc_idx, arr_start_byte, arr_end_byte


class Atlas:
    """Canonical importable persistent latent Atlas (v1)."""

    def __init__(
        self,
        atlas_dir: Path,
        pin: str,
        manifest: dict[str, Any],
        hierarchy: LatentHierarchy,
        envelopes: list[DocumentEnvelope],
        unit_doc_idx: np.ndarray,
        unit_start_byte: np.ndarray,
        unit_end_byte: np.ndarray,
        bank_isolated: SegmentedVectorBank,
        bank_late: SegmentedVectorBank | None,
        withdrawal_ledger: dict[str, dict[str, Any]],
        *,
        encoder: BaseEncoder | None = None,
        device: str = "cpu",
    ) -> None:
        self.atlas_dir = Path(atlas_dir).resolve()
        self.db_path = self.atlas_dir / "atlas.sqlite3"
        self.pin = pin
        self.manifest = manifest
        self.corpus_id = str(manifest["corpus_id"])
        self.corpus_kind = str(manifest["corpus_kind"])
        self.generation = int(manifest["generation"])
        self.encoder_name = str(manifest["encoder"])
        self.default_bank = str(manifest.get("default_bank", "isolated"))
        self.dim = int(manifest["dim"])
        self.device = device
        self._encoder: BaseEncoder | None = encoder

        self.hierarchy = hierarchy
        self.envelopes = envelopes
        self.env_by_doc_id: dict[str, DocumentEnvelope] = {}
        # Latest active doc_idx wins for doc_id lookup; inactive docs retained in envelopes list by doc_idx.
        for env in envelopes:
            if hierarchy.doc_active[env.doc_idx]:
                self.env_by_doc_id[env.doc_id] = env
        self.unit_doc_idx = unit_doc_idx
        self.unit_start_byte = unit_start_byte
        self.unit_end_byte = unit_end_byte
        self.bank_isolated = bank_isolated
        self.bank_late = bank_late
        self.withdrawal_ledger = withdrawal_ledger

        self._segments_by_name: dict[str, dict[str, Any]] = {
            seg["name"]: seg for seg in manifest["segments"]
        }
        self._blob_mmaps: dict[str, np.memmap] = {}
        self._region_primary_docs: list[list[int]] = [[] for _ in range(hierarchy.k_fine)]
        for env in envelopes:
            r = int(hierarchy.doc_primary_region[env.doc_idx])
            if hierarchy.doc_active[env.doc_idx] and 0 <= r < hierarchy.k_fine:
                self._region_primary_docs[r].append(env.doc_idx)

    @property
    def encoder(self) -> BaseEncoder:
        if self._encoder is None:
            self._encoder = make_encoder(self.encoder_name, device=self.device)
        return self._encoder

    def set_encoder(self, encoder: BaseEncoder | Callable, *, dim: int | None = None) -> None:
        self._encoder = make_encoder(
            self.encoder_name, device=self.device, custom_encoder=encoder, dim=dim or self.dim
        )

    def close(self) -> None:
        for mm in self._blob_mmaps.values():
            raw_mm = getattr(mm, "_mmap", None)
            if raw_mm is not None:
                try:
                    raw_mm.close()
                except Exception:
                    pass
        self._blob_mmaps.clear()
        self.bank_isolated.close()
        if self.bank_late is not None:
            self.bank_late.close()

    def __enter__(self) -> "Atlas":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def _get_blob(self, seg_name: str) -> np.memmap:
        cached = self._blob_mmaps.get(seg_name)
        if cached is not None:
            return cached
        seg = self._segments_by_name[seg_name]
        path = checked_path(_resolve_segment_path(self.atlas_dir, seg["docs_bin_path"]), must_exist=True)
        mm = np.memmap(path, dtype=np.uint8, mode="r")
        self._blob_mmaps[seg_name] = mm
        return mm

    def _verify_segment_files(self, *, check_source_blobs: bool = False) -> None:
        for seg in self.manifest["segments"]:
            vpath = checked_path(_resolve_segment_path(self.atlas_dir, seg["vectors_path"]), must_exist=True)
            if file_sha256(vpath) != seg["vectors_sha256"]:
                raise IntegrityError(f"Vector bank SHA-256 mismatch: {vpath}")
            if seg.get("late_vectors_path"):
                lpath = checked_path(_resolve_segment_path(self.atlas_dir, seg["late_vectors_path"]), must_exist=True)
                if file_sha256(lpath) != seg["late_vectors_sha256"]:
                    raise IntegrityError(f"Late vector bank SHA-256 mismatch: {lpath}")
            upath = checked_path(_resolve_segment_path(self.atlas_dir, seg["unit_index_path"]), must_exist=True)
            if file_sha256(upath) != seg["unit_index_sha256"]:
                raise IntegrityError(f"Unit index SHA-256 mismatch: {upath}")
            if check_source_blobs:
                bpath = checked_path(_resolve_segment_path(self.atlas_dir, seg["docs_bin_path"]), must_exist=True)
                if file_sha256(bpath) != seg["docs_bin_sha256"]:
                    raise IntegrityError(f"Source docs.bin SHA-256 mismatch: {bpath}")

    def verify(self, *, check_source_blobs: bool = True) -> dict[str, Any]:
        """Cryptographically verify the manifest, latent hierarchy, envelopes, and pinned banks."""
        pin_check, manifest_check = _read_manifest(self.db_path, self.pin)
        if pin_check != self.pin or manifest_check != self.manifest:
            raise IntegrityError("Live atlas state diverges from committed manifest")
        snap_dir = self.atlas_dir / "snapshots" / self.manifest["snapshot_id"]
        lat_path = checked_path(snap_dir / "latent.npz", self.atlas_dir, must_exist=True)
        env_path = checked_path(snap_dir / "envelopes.json", self.atlas_dir, must_exist=True)
        if file_sha256(lat_path) != self.manifest["latent_sha256"]:
            raise IntegrityError("Latent hierarchy file SHA-256 mismatch")
        if file_sha256(env_path) != self.manifest["envelopes_sha256"]:
            raise IntegrityError("Envelopes file SHA-256 mismatch")
        self._verify_segment_files(check_source_blobs=check_source_blobs)
        return {
            "verified": True,
            "corpus_id": self.corpus_id,
            "pin": self.pin,
            "generation": self.generation,
            "active_docs": int(self.hierarchy.doc_active.sum()),
            "active_units": int(self.hierarchy.fine_counts.sum()),
            "segments": len(self.manifest["segments"]),
        }

    def history(self) -> list[dict[str, Any]]:
        """Return the append-only version history from atlas.sqlite3."""
        with closing(_connect_db(self.db_path, write=False)) as conn:
            rows = conn.execute(
                "SELECT generation, pin, parent_pin, created_utc, event FROM version ORDER BY generation ASC"
            ).fetchall()
        return [
            {
                "generation": int(r[0]),
                "pin": str(r[1]),
                "parent_pin": str(r[2]) if r[2] is not None else None,
                "created_utc": str(r[3]),
                "event": str(r[4]),
            }
            for r in rows
        ]

    def stats(self) -> dict[str, Any]:
        h = self.hierarchy
        non_empty_fine = int((h.fine_counts > 0).sum())
        non_empty_coarse = int((h.coarse_counts > 0).sum())
        return {
            "corpus_id": self.corpus_id,
            "corpus_kind": self.corpus_kind,
            "pin": self.pin,
            "generation": self.generation,
            "encoder": self.encoder_name,
            "dim": self.dim,
            "default_bank": self.default_bank,
            "has_late_bank": self.bank_late is not None,
            "active_docs": int(h.doc_active.sum()),
            "excluded_docs": int(h.doc_excluded.sum()),
            "withdrawn_docs": len(self.withdrawal_ledger),
            "active_units": int(h.fine_counts.sum()),
            "total_units": len(self.bank_isolated),
            "fine_regions_active": non_empty_fine,
            "fine_regions_total": h.k_fine,
            "coarse_regions_active": non_empty_coarse,
            "coarse_regions_total": h.k_coarse,
            "corpus_dispersion": round(float(h.corpus_dispersion), 4),
            "calibration": {k: round(v, 4) for k, v in h.calibration.items()},
        }

    @classmethod
    def load(
        cls,
        atlas_dir: Path | str,
        *,
        pin: str | None = None,
        verify_hashes: bool = True,
        verify_source_blobs: bool = False,
        encoder: BaseEncoder | Callable | None = None,
        device: str = "cpu",
    ) -> "Atlas":
        """Load a persisted Atlas from disk (works cleanly even when raw source blobs are absent)."""
        atlas_path = checked_path(Path(atlas_dir), must_exist=True)
        db_path = checked_path(atlas_path / "atlas.sqlite3", atlas_path, must_exist=True)
        resolved_pin, manifest = _read_manifest(db_path, pin=pin)
        if int(manifest.get("schema_version", 0)) != SCHEMA_VERSION:
            raise IntegrityError(f"Unsupported atlas schema version: {manifest.get('schema_version')}")

        snap_dir = atlas_path / "snapshots" / manifest["snapshot_id"]
        lat_path = checked_path(snap_dir / "latent.npz", atlas_path, must_exist=True)
        env_path = checked_path(snap_dir / "envelopes.json", atlas_path, must_exist=True)
        if verify_hashes:
            if file_sha256(lat_path) != manifest["latent_sha256"]:
                raise IntegrityError(f"Tampered latent.npz in snapshot {manifest['snapshot_id']}")
            if file_sha256(env_path) != manifest["envelopes_sha256"]:
                raise IntegrityError(f"Tampered envelopes.json in snapshot {manifest['snapshot_id']}")

        hierarchy = LatentHierarchy.load(lat_path)
        env_payload = read_json(env_path)
        envelopes = [DocumentEnvelope.from_dict(r) for r in env_payload["documents"]]
        withdrawal_ledger = dict(env_payload.get("withdrawal_ledger") or {})

        dim = int(manifest["dim"])
        vec_paths: list[Path] = []
        late_paths: list[Path] = []
        u_doc_parts: list[np.ndarray] = []
        u_sb_parts: list[np.ndarray] = []
        u_eb_parts: list[np.ndarray] = []
        all_have_late = True

        for seg in manifest["segments"]:
            vpath = checked_path(_resolve_segment_path(atlas_path, seg["vectors_path"]), must_exist=True)
            upath = checked_path(_resolve_segment_path(atlas_path, seg["unit_index_path"]), must_exist=True)
            if verify_hashes:
                if file_sha256(vpath) != seg["vectors_sha256"]:
                    raise IntegrityError(f"Tampered vectors file: {vpath}")
                if file_sha256(upath) != seg["unit_index_sha256"]:
                    raise IntegrityError(f"Tampered unit_index file: {upath}")
            vec_paths.append(vpath)
            if seg.get("late_vectors_path"):
                lpath = checked_path(_resolve_segment_path(atlas_path, seg["late_vectors_path"]), must_exist=True)
                if verify_hashes and file_sha256(lpath) != seg["late_vectors_sha256"]:
                    raise IntegrityError(f"Tampered late vectors file: {lpath}")
                late_paths.append(lpath)
            else:
                all_have_late = False
            if verify_source_blobs:
                bpath = checked_path(_resolve_segment_path(atlas_path, seg["docs_bin_path"]), must_exist=True)
                if file_sha256(bpath) != seg["docs_bin_sha256"]:
                    raise IntegrityError(f"Tampered source docs.bin: {bpath}")
            with np.load(upath, allow_pickle=False) as uz:
                u_doc_parts.append(uz["doc_idx"].astype(np.int32))
                u_sb_parts.append(uz["start_byte"].astype(np.int32))
                u_eb_parts.append(uz["end_byte"].astype(np.int32))

        bank_isolated = SegmentedVectorBank.from_paths(vec_paths, dim=dim)
        bank_late = SegmentedVectorBank.from_paths(late_paths, dim=dim) if (all_have_late and late_paths) else None
        unit_doc_idx = np.concatenate(u_doc_parts) if len(u_doc_parts) > 1 else u_doc_parts[0]
        unit_start_byte = np.concatenate(u_sb_parts) if len(u_sb_parts) > 1 else u_sb_parts[0]
        unit_end_byte = np.concatenate(u_eb_parts) if len(u_eb_parts) > 1 else u_eb_parts[0]

        enc_obj = None
        if encoder is not None:
            enc_obj = make_encoder(
                str(manifest["encoder"]), device=device, custom_encoder=encoder, dim=dim
            )
        return cls(
            atlas_dir=atlas_path,
            pin=resolved_pin,
            manifest=manifest,
            hierarchy=hierarchy,
            envelopes=envelopes,
            unit_doc_idx=unit_doc_idx,
            unit_start_byte=unit_start_byte,
            unit_end_byte=unit_end_byte,
            bank_isolated=bank_isolated,
            bank_late=bank_late,
            withdrawal_ledger=withdrawal_ledger,
            encoder=enc_obj,
            device=device,
        )

    @classmethod
    def build(
        cls,
        source: str | Path | Any,
        out_dir: str | Path,
        *,
        encoder: str = "auto",
        mode: str = "isolated",
        include_late: bool = False,
        k_fine: int | None = None,
        k_coarse: int | None = None,
        corpus_id: str | None = None,
        rfc_pin: str | None = None,
        device: str = "cpu",
        custom_encoder: BaseEncoder | Callable | None = None,
        custom_dim: int | None = None,
        verify_source_hashes: bool = True,
        overwrite: bool = False,
    ) -> "Atlas":
        """Build and persist a versioned latent Atlas on disk.

        `source` may be:
          1. A precomputed enc_full corpus name (e.g. 'dolphin_morgan', 'icici_full', 'musique_dev_full',
             'code_sutra_tools', 'code_lsr_experiments');
          2. A Path to a precomputed enc_full corpus folder, an RFC SOURCES.json / publications.sqlite3
             fixture, or any directory of text/code documents;
          3. A bench/schema.py Corpus object;
          4. A sequence of Document objects or dicts with {'doc_id', 'text', ...}.
        """
        check_ram_guard(declared_additional_gb=4.0, admission=True)
        t0 = monotonic()
        if mode not in {"isolated", "late", "both"}:
            raise ValueError(f"Unsupported mode {mode!r}; expected 'isolated', 'late', or 'both'")
        out_path = checked_path(Path(out_dir), must_exist=False)
        if (out_path / "atlas.sqlite3").exists() and not overwrite:
            raise FileExistsError(f"Atlas already exists at {out_path}; pass overwrite=True or use load()")
        if overwrite and out_path.exists():
            # Keep safe: only overwrite an existing atlas directory we own (never arbitrary directories).
            if not (out_path / "atlas.sqlite3").is_file():
                raise ValueError(f"Refusing overwrite on non-atlas directory: {out_path}")
            shutil.rmtree(out_path)
        out_path.mkdir(parents=True, exist_ok=True)
        _init_db(out_path / "atlas.sqlite3")

        # Determine if `source` refers to a precomputed enc_full corpus.
        precomputed_dir: Path | None = None
        if isinstance(source, str) and (ENC_FULL_ROOT / source / "meta.json").is_file():
            precomputed_dir = ENC_FULL_ROOT / source
        elif isinstance(source, (str, Path)):
            cand = Path(source)
            if cand.is_dir() and (cand / "meta.json").is_file() and (cand / "unit_index.npz").is_file():
                precomputed_dir = cand

        if precomputed_dir is not None and custom_encoder is None:
            return cls._build_from_precomputed(
                precomputed_dir=checked_path(precomputed_dir, must_exist=True),
                out_path=out_path,
                encoder=encoder,
                mode=mode,
                include_late=include_late or (mode in {"late", "both"}),
                k_fine=k_fine,
                k_coarse=k_coarse,
                corpus_id=corpus_id,
                device=device,
                verify_source_hashes=verify_source_hashes,
                started=t0,
            )

        # Otherwise build from a loader Corpus, a corpus_dir, or an iterable of docs.
        if hasattr(source, "documents") and isinstance(source.documents, dict) and hasattr(source, "id"):
            cid = corpus_id or str(source.id).replace("/", "_")
            corpus_kind = _detect_corpus_kind(cid)
            raw_docs = _normalize_doc_inputs(source.documents.values(), corpus_kind=corpus_kind)
            source_origin = f"loader:{source.id}"
        elif isinstance(source, (str, Path)):
            cid_auto, corpus_kind, raw_docs = _load_source_directory(Path(source), rfc_pin=rfc_pin)
            cid = corpus_id or cid_auto
            source_origin = str(Path(source).resolve())
        elif isinstance(source, Iterable):
            cid = corpus_id or "custom_corpus"
            corpus_kind = _detect_corpus_kind(cid)
            raw_docs = _normalize_doc_inputs(source, corpus_kind=corpus_kind)
            source_origin = "in_memory_documents"
        else:
            raise TypeError(f"Unsupported atlas build source: {type(source).__name__}")

        if not raw_docs:
            raise ValueError("No admissible documents supplied to build()")

        # Detect duplicate doc_ids early.
        seen_ids: set[str] = set()
        for row in raw_docs:
            if row["doc_id"] in seen_ids:
                raise ValueError(f"Duplicate doc_id in build input: {row['doc_id']}")
            seen_ids.add(row["doc_id"])

        enc_name = "bge_isolated" if encoder == "auto" else encoder
        if mode == "late" and enc_name == "bge_isolated":
            enc_name = "nomic_isolated"
        enc_obj = make_encoder(enc_name, device=device, custom_encoder=custom_encoder, dim=custom_dim)
        want_late = bool(include_late or mode in {"late", "both"})
        obsoleted_rfcs = detect_obsoleted_rfcs([r["text"] for r in raw_docs]) if corpus_kind == "rfc" else set()

        seg_meta, envelopes, u_doc_idx, u_sb, u_eb = _stage_and_encode_segment(
            out_path / "base",
            raw_docs,
            corpus_kind=corpus_kind,
            encoder=enc_obj,
            encode_late=want_late,
            start_doc_idx=0,
            start_unit_idx=0,
            source_bank_name="base",
            obsoleted_rfcs=obsoleted_rfcs,
        )
        # Store relative paths inside atlas_dir for portability.
        for key in ("docs_bin_path", "unit_index_path", "vectors_path", "late_vectors_path"):
            if seg_meta.get(key):
                seg_meta[key] = _store_rel_or_abs(out_path, Path(seg_meta[key]))

        n_docs = len(envelopes)
        doc_unit_starts = np.asarray([e.unit_start for e in envelopes], dtype=np.int32)
        doc_unit_ends = np.asarray([e.unit_end for e in envelopes], dtype=np.int32)
        doc_active = np.ones(n_docs, dtype=bool)
        doc_excluded = np.zeros(n_docs, dtype=bool)

        vec_path = _resolve_segment_path(out_path, seg_meta["vectors_path"])
        bank_iso = SegmentedVectorBank.from_paths([vec_path], dim=enc_obj.dim)
        bank_late = (
            SegmentedVectorBank.from_paths([_resolve_segment_path(out_path, seg_meta["late_vectors_path"])], dim=enc_obj.dim)
            if seg_meta.get("late_vectors_path")
            else None
        )
        primary_bank = bank_late if (mode == "late" and bank_late is not None) else bank_iso
        hierarchy = build_hierarchy(
            bank=primary_bank,
            unit_doc_idx=u_doc_idx,
            doc_unit_starts=doc_unit_starts,
            doc_unit_ends=doc_unit_ends,
            doc_active=doc_active,
            doc_excluded=doc_excluded,
            k_fine=k_fine,
            k_coarse=k_coarse,
        )
        # Update envelopes with assigned primary & coarse regions.
        final_envelopes = [
            DocumentEnvelope(
                **{
                    **e.to_dict(),
                    "superseded_by": e.superseded_by,
                    "primary_region": int(hierarchy.doc_primary_region[e.doc_idx]),
                    "coarse_region": int(hierarchy.fine_to_coarse[hierarchy.doc_primary_region[e.doc_idx]])
                    if hierarchy.doc_primary_region[e.doc_idx] >= 0
                    else -1,
                }
            )
            for e in envelopes
        ]
        return cls._finalize_commit(
            out_path=out_path,
            expected_parent=None,
            generation=0,
            event="build",
            corpus_id=cid,
            corpus_kind=corpus_kind,
            source_origin=source_origin,
            encoder_name=enc_obj.name,
            dim=enc_obj.dim,
            default_bank=mode,
            segments=[seg_meta],
            hierarchy=hierarchy,
            envelopes=final_envelopes,
            withdrawal_ledger={},
            unit_doc_idx=u_doc_idx,
            unit_start_byte=u_sb,
            unit_end_byte=u_eb,
            bank_isolated=bank_iso,
            bank_late=bank_late,
            encoder_obj=enc_obj,
            device=device,
            build_wall_s=round(monotonic() - t0, 3),
        )

    @classmethod
    def _build_from_precomputed(
        cls,
        *,
        precomputed_dir: Path,
        out_path: Path,
        encoder: str,
        mode: str,
        include_late: bool,
        k_fine: int | None,
        k_coarse: int | None,
        corpus_id: str | None,
        device: str,
        verify_source_hashes: bool,
        started: float,
    ) -> "Atlas":
        meta = read_json(precomputed_dir / "meta.json")
        name = str(meta["corpus"])
        cid = corpus_id or name
        corpus_kind = _detect_corpus_kind(name, str(meta.get("source_root", "")))

        # Check available complete banks in precomputed_dir.
        def bank_ready(enc_key: str) -> dict[str, Any] | None:
            mpath = precomputed_dir / enc_key / "meta.json"
            vpath = precomputed_dir / enc_key / "vectors.npy"
            if not (mpath.is_file() and vpath.is_file()):
                return None
            bmeta = read_json(mpath)
            if bmeta.get("status") != "complete":
                return None
            if bmeta.get("roster_sha256") != meta["roster_sha256"]:
                raise IntegrityError(f"{name}/{enc_key}: roster_sha256 mismatch vs corpus meta.json")
            return bmeta

        iso_key: str
        if encoder == "auto":
            if mode in {"late", "both"} and bank_ready("nomic_isolated") is not None:
                iso_key = "nomic_isolated"
            elif bank_ready("nomic_isolated") is not None:
                iso_key = "nomic_isolated"
            elif bank_ready("bge_isolated") is not None:
                iso_key = "bge_isolated"
            else:
                raise FileNotFoundError(f"No complete precomputed isolated bank found in {precomputed_dir}")
        else:
            iso_key = "nomic_isolated" if encoder == "nomic_late" else encoder

        iso_meta = bank_ready(iso_key)
        if iso_meta is None:
            raise FileNotFoundError(f"Precomputed bank {name}/{iso_key} is missing or incomplete")

        late_meta: dict[str, Any] | None = None
        if include_late and iso_key == "nomic_isolated":
            late_meta = bank_ready("nomic_late")
            if mode == "late" and late_meta is None:
                raise FileNotFoundError(f"Requested mode='late' but {name}/nomic_late is incomplete")
        elif mode == "late":
            raise ValueError(f"mode='late' requires nomic_isolated + nomic_late (got {iso_key})")

        # Cross-verify against checked-in precompute/MANIFEST.json when present.
        if PRECOMPUTE_MANIFEST.is_file():
            pman = read_json(PRECOMPUTE_MANIFEST)
            c_entry = pman.get("corpora", {}).get(name)
            if c_entry and c_entry.get("roster_sha256") != meta["roster_sha256"]:
                raise IntegrityError(f"{name}: staged meta.json differs from precompute/MANIFEST.json")

        docs_bin_path = checked_path(precomputed_dir / "docs.bin", precomputed_dir, must_exist=True)
        docs_jsonl_path = checked_path(precomputed_dir / "docs.jsonl", precomputed_dir, must_exist=True)
        unit_index_path = checked_path(precomputed_dir / "unit_index.npz", precomputed_dir, must_exist=True)
        vec_path = checked_path(precomputed_dir / iso_key / "vectors.npy", precomputed_dir, must_exist=True)
        late_path = (
            checked_path(precomputed_dir / "nomic_late" / "vectors.npy", precomputed_dir, must_exist=True)
            if late_meta is not None
            else None
        )

        if verify_source_hashes:
            if file_sha256(docs_jsonl_path) != meta["docs_jsonl_sha256"]:
                raise IntegrityError(f"{name}: docs.jsonl SHA-256 mismatch")
            if file_sha256(unit_index_path) != meta["unit_index_sha256"]:
                raise IntegrityError(f"{name}: unit_index.npz SHA-256 mismatch")
            if file_sha256(docs_bin_path) != meta["docs_bin_sha256"]:
                raise IntegrityError(f"{name}: docs.bin SHA-256 mismatch")
            if file_sha256(vec_path) != iso_meta["array_sha256"]:
                raise IntegrityError(f"{name}/{iso_key}: vectors.npy SHA-256 mismatch")
            if late_path is not None and late_meta is not None:
                if file_sha256(late_path) != late_meta["array_sha256"]:
                    raise IntegrityError(f"{name}/nomic_late: vectors.npy SHA-256 mismatch")

        docs_rows = read_jsonl(docs_jsonl_path)
        n_docs = len(docs_rows)
        with np.load(unit_index_path, allow_pickle=False) as uz:
            u_doc_idx = uz["doc_idx"].astype(np.int32)
            u_sb = uz["start_byte"].astype(np.int32)
            u_eb = uz["end_byte"].astype(np.int32)

        icici_manifest = None
        icici_sup = None
        icici_admissible: set[str] | None = None
        if corpus_kind == "icici" and (ICICI_ROOT / "manifest.jsonl").is_file():
            icici_manifest, icici_sup, icici_admissible = load_icici_catalog(ICICI_ROOT)

        doc_active = np.ones(n_docs, dtype=bool)
        doc_excluded = np.zeros(n_docs, dtype=bool)
        envelopes: list[DocumentEnvelope] = []
        doc_unit_starts = np.empty(n_docs, dtype=np.int32)
        doc_unit_ends = np.empty(n_docs, dtype=np.int32)

        for i, drow in enumerate(docs_rows):
            did = str(drow["doc_id"])
            title = str(drow.get("title") or did)
            src = str(drow.get("source") or did)
            doc_unit_starts[i] = int(drow["unit_start"])
            doc_unit_ends[i] = int(drow["unit_end"])

            is_admissible = allowed_title(title) and allowed_path(Path(src))
            if icici_admissible is not None:
                is_admissible = is_admissible and (did in icici_admissible)
            if not is_admissible:
                doc_active[i] = False
                doc_excluded[i] = True
                # Store minimal scrubbed tombstone envelope for excluded doc (never surfaced or openable).
                envelopes.append(
                    DocumentEnvelope(
                        doc_idx=i,
                        doc_id=f"EXCLUDED_{i}",
                        title="",
                        doc_type="excluded",
                        date="",
                        status="excluded",
                        source="",
                        sha256=str(drow["sha256"]),
                        bytes=int(drow["bytes"]),
                        unit_start=int(drow["unit_start"]),
                        unit_end=int(drow["unit_end"]),
                        blob_start=int(drow["blob_start"]),
                        blob_end=int(drow["blob_end"]),
                        source_bank="base",
                    )
                )
                continue

            envelopes.append(
                build_envelope_for_doc(
                    corpus_kind=corpus_kind,
                    doc_idx=i,
                    doc_id=did,
                    title=title,
                    source=src,
                    sha256_hex=str(drow["sha256"]),
                    n_bytes=int(drow["bytes"]),
                    unit_start=int(drow["unit_start"]),
                    unit_end=int(drow["unit_end"]),
                    blob_start=int(drow["blob_start"]),
                    blob_end=int(drow["blob_end"]),
                    icici_manifest=icici_manifest,
                    icici_supersession=icici_sup,
                    source_bank="base",
                )
            )

        dim = int(ENCODER_SPECS[iso_key]["dim"])
        bank_iso = SegmentedVectorBank.from_paths([vec_path], dim=dim)
        bank_late = SegmentedVectorBank.from_paths([late_path], dim=dim) if late_path is not None else None
        primary_bank = bank_late if (mode == "late" and bank_late is not None) else bank_iso

        hierarchy = build_hierarchy(
            bank=primary_bank,
            unit_doc_idx=u_doc_idx,
            doc_unit_starts=doc_unit_starts,
            doc_unit_ends=doc_unit_ends,
            doc_active=doc_active,
            doc_excluded=doc_excluded,
            k_fine=k_fine,
            k_coarse=k_coarse,
        )

        final_envelopes = [
            DocumentEnvelope(
                **{
                    **e.to_dict(),
                    "superseded_by": e.superseded_by,
                    "primary_region": int(hierarchy.doc_primary_region[e.doc_idx]),
                    "coarse_region": int(hierarchy.fine_to_coarse[hierarchy.doc_primary_region[e.doc_idx]])
                    if hierarchy.doc_primary_region[e.doc_idx] >= 0
                    else -1,
                }
            )
            for e in envelopes
        ]

        seg_meta = {
            "name": "base",
            "docs_bin_path": str(docs_bin_path.resolve()),
            "docs_bin_sha256": str(meta["docs_bin_sha256"]),
            "unit_index_path": str(unit_index_path.resolve()),
            "unit_index_sha256": str(meta["unit_index_sha256"]),
            "vectors_path": str(vec_path.resolve()),
            "vectors_sha256": str(iso_meta["array_sha256"]),
            "late_vectors_path": str(late_path.resolve()) if late_path is not None else None,
            "late_vectors_sha256": str(late_meta["array_sha256"]) if late_meta is not None else None,
            "doc_offset": 0,
            "doc_count": n_docs,
            "unit_offset": 0,
            "unit_count": int(meta["units"]),
        }

        return cls._finalize_commit(
            out_path=out_path,
            expected_parent=None,
            generation=0,
            event=f"build_precomputed:{name}:{iso_key}",
            corpus_id=cid,
            corpus_kind=corpus_kind,
            source_origin=str(precomputed_dir.resolve()),
            encoder_name=iso_key,
            dim=dim,
            default_bank=mode,
            segments=[seg_meta],
            hierarchy=hierarchy,
            envelopes=final_envelopes,
            withdrawal_ledger={},
            unit_doc_idx=u_doc_idx,
            unit_start_byte=u_sb,
            unit_end_byte=u_eb,
            bank_isolated=bank_iso,
            bank_late=bank_late,
            encoder_obj=None,
            device=device,
            build_wall_s=round(monotonic() - started, 3),
        )

    @classmethod
    def _finalize_commit(
        cls,
        *,
        out_path: Path,
        expected_parent: str | None,
        generation: int,
        event: str,
        corpus_id: str,
        corpus_kind: str,
        source_origin: str,
        encoder_name: str,
        dim: int,
        default_bank: str,
        segments: list[dict[str, Any]],
        hierarchy: LatentHierarchy,
        envelopes: list[DocumentEnvelope],
        withdrawal_ledger: dict[str, dict[str, Any]],
        unit_doc_idx: np.ndarray,
        unit_start_byte: np.ndarray,
        unit_end_byte: np.ndarray,
        bank_isolated: SegmentedVectorBank,
        bank_late: SegmentedVectorBank | None,
        encoder_obj: BaseEncoder | None,
        device: str,
        build_wall_s: float,
    ) -> "Atlas":
        snap_id = (
            f"g{generation:04d}_"
            f"{json_sha256({'gen': generation, 'ev': event, 'n': len(envelopes), 'u': int(hierarchy.fine_counts.sum())})[:10]}_"
            f"{secrets.token_hex(3)}"
        )
        snap_dir = out_path / "snapshots" / snap_id
        snap_dir.mkdir(parents=True, exist_ok=True)
        lat_path = snap_dir / "latent.npz"
        env_path = snap_dir / "envelopes.json"

        try:
            hierarchy.save(lat_path)
            env_payload = {
                "schema_version": SCHEMA_VERSION,
                "corpus_id": corpus_id,
                "generation": generation,
                "documents": [e.to_dict() for e in envelopes],
                "withdrawal_ledger": withdrawal_ledger,
            }
            atomic_write_json(env_path, env_payload, indent=None)

            manifest = {
                "schema_version": SCHEMA_VERSION,
                "corpus_id": corpus_id,
                "corpus_kind": corpus_kind,
                "source_origin": source_origin,
                "generation": generation,
                "parent_pin": expected_parent,
                "event": event,
                "created_utc": utc_now(),
                "encoder": encoder_name,
                "encoder_spec": ENCODER_SPECS.get(encoder_name, {"name": encoder_name, "dim": dim}),
                "dim": dim,
                "default_bank": default_bank,
                "has_late_bank": bank_late is not None,
                "snapshot_id": snap_id,
                "latent_sha256": file_sha256(lat_path),
                "envelopes_sha256": file_sha256(env_path),
                "segments": segments,
                "active_docs": int(hierarchy.doc_active.sum()),
                "excluded_docs": int(hierarchy.doc_excluded.sum()),
                "withdrawn_docs": len(withdrawal_ledger),
                "active_units": int(hierarchy.fine_counts.sum()),
                "total_units": len(bank_isolated),
                "k_fine": hierarchy.k_fine,
                "k_coarse": hierarchy.k_coarse,
                "build_wall_s": build_wall_s,
                "training_tokens": 0,
            }
            pin = _commit_manifest(out_path / "atlas.sqlite3", expected_parent, event, manifest)
        except Exception:
            shutil.rmtree(snap_dir, ignore_errors=True)
            raise
        return cls(
            atlas_dir=out_path,
            pin=pin,
            manifest=manifest,
            hierarchy=hierarchy,
            envelopes=envelopes,
            unit_doc_idx=unit_doc_idx,
            unit_start_byte=unit_start_byte,
            unit_end_byte=unit_end_byte,
            bank_isolated=bank_isolated,
            bank_late=bank_late,
            withdrawal_ledger=withdrawal_ledger,
            encoder=encoder_obj,
            device=device,
        )

    def _active_bank(self, bank_choice: str) -> tuple[SegmentedVectorBank, str]:
        choice = self.default_bank if bank_choice == "default" else bank_choice
        if choice == "isolated":
            return self.bank_isolated, "isolated"
        if choice == "late":
            if self.bank_late is None:
                raise ValueError(f"Atlas {self.corpus_id} does not contain a late vector bank")
            return self.bank_late, "late"
        if choice == "both":
            if self.bank_late is None:
                return self.bank_isolated, "isolated"
            return self.bank_isolated, "both"
        raise ValueError(f"Invalid bank={bank_choice!r}; expected 'default', 'isolated', 'late', or 'both'")

    def _format_pointer(self, doc_id: str, start_byte: int, end_byte: int) -> str:
        return f"{doc_id}@{start_byte}-{end_byte}"

    def _parse_pointer(self, pointer: str | dict[str, Any]) -> tuple[str | None, str, int | None, int | None, str | None]:
        """Parse pointer string or representative dict -> (optional_pin, doc_id, start_byte, end_byte, expected_span_sha)."""
        if isinstance(pointer, dict):
            ptr_str = pointer.get("pointer")
            if ptr_str:
                p_pin, doc_id, sb, eb, _ = self._parse_pointer(str(ptr_str))
                return (
                    pointer.get("pin") or p_pin,
                    doc_id,
                    sb,
                    eb,
                    pointer.get("span_sha256"),
                )
            return (
                pointer.get("pin"),
                str(pointer["doc_id"]),
                int(pointer["start_byte"]) if "start_byte" in pointer else None,
                int(pointer["end_byte"]) if "end_byte" in pointer else None,
                pointer.get("span_sha256"),
            )
        raw = str(pointer).strip()
        m = _POINTER_URI_RE.fullmatch(raw)
        if m:
            _, pin_str, doc_id, sb, eb = m.groups()
            return pin_str, doc_id, (int(sb) if sb is not None else None), (int(eb) if eb is not None else None), None
        m = _POINTER_SHORT_RE.fullmatch(raw)
        if m:
            doc_id, sb, eb = m.groups()
            return None, doc_id, int(sb), int(eb), None
        if raw:
            return None, raw, None, None, None
        raise ValueError(f"Malformed pointer: {pointer!r}")

    def open(
        self,
        pointer: str | dict[str, Any],
        *,
        pin: str | None = None,
        context_bytes: int = 0,
        max_bytes: int | None = None,
    ) -> OpenedSpan:
        """Open a pointer and cryptographically verify exact source bytes against the pinned SHA-256."""
        ptr_pin, doc_id, start_byte, end_byte, expected_span_sha = self._parse_pointer(pointer)
        target_pin = pin or ptr_pin
        if target_pin is not None and target_pin != self.pin:
            # Support full pin or unambiguous prefix lookup against version history.
            if not self.pin.startswith(target_pin):
                hist = Atlas.load(self.atlas_dir, pin=target_pin, verify_hashes=True, device=self.device)
                return hist.open(
                    {"doc_id": doc_id, "start_byte": start_byte, "end_byte": end_byte}
                    if start_byte is not None and end_byte is not None
                    else doc_id,
                    context_bytes=context_bytes,
                    max_bytes=max_bytes,
                )

        env = self.env_by_doc_id.get(doc_id)
        if env is None or not self.hierarchy.doc_active[env.doc_idx] or self.hierarchy.doc_excluded[env.doc_idx]:
            if doc_id in self.withdrawal_ledger:
                raise UnavailablePointerError(
                    f"Document {doc_id!r} was withdrawn at generation {self.withdrawal_ledger[doc_id]['withdrawn_at_gen']} "
                    f"and cannot be opened at pin {self.pin[:12]}"
                )
            raise UnavailablePointerError(f"Pointer document {doc_id!r} is unavailable at pin {self.pin[:12]}")

        if max_bytes is not None and env.bytes > max_bytes:
            raise ValueError(f"Document {doc_id!r} ({env.bytes} bytes) exceeds max_bytes={max_bytes}")

        blob = self._get_blob(env.source_bank)
        doc_bytes = bytes(blob[env.blob_start : env.blob_end])
        if len(doc_bytes) != env.bytes or bytes_sha256(doc_bytes) != env.sha256:
            raise IntegrityError(f"Pinned source SHA-256 verification failed for {doc_id!r}")

        if start_byte is None or end_byte is None:
            sb, eb = 0, len(doc_bytes)
        else:
            sb, eb = int(start_byte), int(end_byte)
            if sb < 0 or eb < sb or eb > len(doc_bytes):
                raise ValueError(f"Byte span [{sb}, {eb}) out of bounds for {doc_id!r} ({len(doc_bytes)} bytes)")
            if context_bytes > 0:
                # Expand along exact unit boundaries within the same document.
                lo_u, hi_u = env.unit_start, env.unit_end
                starts = self.unit_start_byte[lo_u:hi_u]
                ends = self.unit_end_byte[lo_u:hi_u]
                if len(starts):
                    half = max(0, int(context_bytes) - (eb - sb)) // 2
                    left_i = int(np.searchsorted(starts, max(0, sb - half), side="left"))
                    left_i = min(left_i, len(starts) - 1)
                    right_i = int(np.searchsorted(ends, min(len(doc_bytes), eb + half), side="right")) - 1
                    right_i = max(left_i, min(right_i, len(ends) - 1))
                    sb = min(sb, int(starts[left_i]))
                    eb = max(eb, int(ends[right_i]))

        span_bytes = doc_bytes[sb:eb]
        span_sha = bytes_sha256(span_bytes)
        if expected_span_sha is not None and context_bytes == 0 and span_sha != expected_span_sha:
            raise IntegrityError(f"Pinned span SHA-256 mismatch for {doc_id}@{sb}-{eb}")
        try:
            text = span_bytes.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise IntegrityError(f"Invalid UTF-8 slice for {doc_id}@{sb}-{eb}") from exc
        check_text_safe(text, label=f"{doc_id}@{sb}-{eb}")

        return OpenedSpan(
            pointer=self._format_pointer(env.doc_id, sb, eb),
            doc_id=env.doc_id,
            title=env.title,
            doc_type=env.doc_type,
            date=env.date,
            status=env.status,
            ref_no=env.ref_no,
            source=env.source,
            start_byte=sb,
            end_byte=eb,
            text=text,
            doc_sha256=env.sha256,
            span_sha256=span_sha,
            version_pin=self.pin,
            generation=self.generation,
            bytes_verified=len(doc_bytes),
        )

    def map(
        self,
        query: str,
        k_regions: int = 5,
        *,
        bank: str = "default",
        scan_mode: str = "auto",
        summarizer: str | Callable[[dict[str, Any]], dict[str, Any] | str] = "none",
        max_representatives: int = 3,
        candidate_regions: int | None = None,
        pin: str | None = None,
    ) -> OrientationMap:
        """Answer a natural-language query with a latent-derived OrientationMap + structured RegionRecords."""
        if pin is not None and pin != self.pin and not self.pin.startswith(pin):
            hist = Atlas.load(
                self.atlas_dir, pin=pin, verify_hashes=True, encoder=self._encoder, device=self.device
            )
            return hist.map(
                query,
                k_regions=k_regions,
                bank=bank,
                scan_mode=scan_mode,
                summarizer=summarizer,
                max_representatives=max_representatives,
                candidate_regions=candidate_regions,
            )

        t_start = monotonic()
        query_clean = clean_whitespace(query, 600)
        if not query_clean:
            raise ValueError("Query must be non-empty")
        k_regions = max(1, int(k_regions))

        # 1. Encode full query + decomposed latent query aspects in one batch (zero corpus text read!).
        t_enc0 = monotonic()
        aspects = _extract_query_aspects(query_clean)
        q_batch = self.encoder.encode_queries([query_clean, *aspects])
        q_vec = l2_normalize_np(q_batch[0])
        aspect_vecs = q_batch[1:] if len(aspects) else np.zeros((0, self.dim), dtype=np.float32)
        encode_ms = (monotonic() - t_enc0) * 1000.0

        h = self.hierarchy
        active_unit_total = int(h.fine_counts.sum())
        active_doc_total = int(h.doc_active.sum())
        if active_unit_total == 0:
            empty_abs = AbsenceReport(
                coverage_tier="sparse_or_absent",
                alignment_z=0.0,
                best_unit_cos=0.0,
                corpus_bg_p95=float(h.calibration.get("bg_p95", 0.5)),
                absent_aspects=[],
                outside_top_regions=[],
                temporal_gaps=[],
                authority_gaps=[],
                withdrawn_nearby=[],
                notes=["Atlas currently has zero active documents."],
            )
            return OrientationMap(
                query=query_clean,
                corpus_id=self.corpus_id,
                version_pin=self.pin,
                generation=self.generation,
                encoder=self.encoder_name,
                bank=bank,
                scan_mode="exact",
                text=f"ATLAS ORIENTATION MAP | corpus={self.corpus_id} | empty corpus",
                summary="Atlas has zero active documents.",
                regions=[],
                absence=empty_abs,
                stats={"units_scored": 0, "units_total": 0, "docs_scored": 0, "docs_total": 0, "latency_ms": 0.0},
            )

        # 2. Multi-scale latent scoring: coarse regions, fine regions, ALL active docs, and units.
        s_coarse = h.coarse_centroids @ q_vec
        s_fine = h.fine_centroids @ q_vec
        s_fine = np.where(h.fine_counts > 0, s_fine, -2.0)

        doc_vecs_f32 = h.doc_vecs.astype(np.float32)
        s_doc_raw = doc_vecs_f32 @ q_vec
        s_doc_live = np.where(h.doc_active, s_doc_raw, -2.0)

        vec_bank, active_bank_label = self._active_bank(bank)
        use_exact = (
            scan_mode == "exact"
            or (scan_mode == "auto" and active_unit_total <= 300_000)
        )
        effective_scan = "exact" if use_exact else "hierarchical"

        if use_exact:
            unit_ids = np.flatnonzero(h.unit_fine_id >= 0).astype(np.int32)
            if active_bank_label == "both" and self.bank_late is not None:
                s_iso_all = self.bank_isolated.dot_all(q_vec)[unit_ids]
                s_late_all = self.bank_late.dot_all(q_vec)[unit_ids]
                # Parameter-free RRF_k60 on raw full-dimensional scores (per DESIGN.md §2.3.2).
                ord_iso = np.argsort(-s_iso_all, kind="stable")
                ord_late = np.argsort(-s_late_all, kind="stable")
                r_iso = np.empty(len(unit_ids), dtype=np.int32)
                r_late = np.empty(len(unit_ids), dtype=np.int32)
                r_iso[ord_iso] = np.arange(len(unit_ids), dtype=np.int32)
                r_late[ord_late] = np.arange(len(unit_ids), dtype=np.int32)
                rrf = 1.0 / (61.0 + r_iso) + 1.0 / (61.0 + r_late)
                # Keep raw isolated/late max cosine for calibrated descriptors while ordering by RRF.
                unit_rank_scores = rrf.astype(np.float32)
                unit_cos = np.maximum(s_iso_all, s_late_all).astype(np.float32)
            else:
                unit_cos = vec_bank.dot_all(q_vec)[unit_ids].astype(np.float32)
                unit_rank_scores = unit_cos
        else:
            # Multi-scale hierarchical scan: score ALL units in top candidate fine regions + top active docs.
            n_cand_r = candidate_regions or min(h.k_fine, max(20, k_regions * 4))
            top_r_ids = np.argsort(-s_fine, kind="stable")[:n_cand_r]
            parts: list[np.ndarray] = [h.region_units(int(r)) for r in top_r_ids if h.fine_counts[int(r)] > 0]
            top_d_n = min(active_doc_total, 256)
            top_d_ids = np.argpartition(-s_doc_live, top_d_n - 1)[:top_d_n] if active_doc_total > top_d_n else np.flatnonzero(h.doc_active)
            for d in top_d_ids:
                if h.doc_active[int(d)]:
                    env = self.envelopes[int(d)]
                    if env.unit_end > env.unit_start:
                        parts.append(np.arange(env.unit_start, env.unit_end, dtype=np.int32))
            unit_ids = np.unique(np.concatenate(parts)) if parts else np.zeros(0, dtype=np.int32)
            unit_ids = unit_ids[h.unit_fine_id[unit_ids] >= 0]
            if active_bank_label == "both" and self.bank_late is not None:
                s_iso_sub = self.bank_isolated.dot_rows(unit_ids, q_vec)
                s_late_sub = self.bank_late.dot_rows(unit_ids, q_vec)
                ord_iso = np.argsort(-s_iso_sub, kind="stable")
                ord_late = np.argsort(-s_late_sub, kind="stable")
                r_iso = np.empty(len(unit_ids), dtype=np.int32)
                r_late = np.empty(len(unit_ids), dtype=np.int32)
                r_iso[ord_iso] = np.arange(len(unit_ids), dtype=np.int32)
                r_late[ord_late] = np.arange(len(unit_ids), dtype=np.int32)
                unit_rank_scores = (1.0 / (61.0 + r_iso) + 1.0 / (61.0 + r_late)).astype(np.float32)
                unit_cos = np.maximum(s_iso_sub, s_late_sub).astype(np.float32)
            else:
                unit_cos = vec_bank.dot_rows(unit_ids, q_vec)
                unit_rank_scores = unit_cos

        units_scored = int(len(unit_ids))
        # Take top global neighborhood (up to 512 scored units) for region aggregation and witness assembly.
        top_n = min(units_scored, max(128, k_regions * 64))
        if units_scored > top_n:
            top_local = np.argpartition(-unit_rank_scores, top_n - 1)[:top_n]
            top_local = top_local[np.argsort(-unit_rank_scores[top_local], kind="stable")]
        else:
            top_local = np.argsort(-unit_rank_scores, kind="stable")

        top_units = unit_ids[top_local]
        top_cos = unit_cos[top_local]
        best_unit_cos = float(top_cos[0]) if len(top_cos) else 0.0

        # Group scored neighborhood units by fine region.
        region_hits: dict[int, list[tuple[float, int, int]]] = defaultdict(list)  # r -> [(cos, uid, doc_idx)]
        for cos_val, uid in zip(top_cos.tolist(), top_units.tolist(), strict=True):
            r = int(h.unit_fine_id[uid])
            if r >= 0:
                region_hits[r].append((float(cos_val), int(uid), int(self.unit_doc_idx[uid])))

        # Also compute exact per-region witness summary over all scored units for candidate fine regions.
        candidate_r_set = set(region_hits.keys())
        for r in np.argsort(-s_fine, kind="stable")[: max(k_regions * 2, 10)]:
            if h.fine_counts[int(r)] > 0:
                candidate_r_set.add(int(r))

        bg_mean = float(h.calibration.get("bg_mean", 0.35))
        bg_std = float(max(h.calibration.get("bg_std", 0.10), 1e-4))
        bg_p90 = float(h.calibration.get("bg_p90", 0.50))
        bg_p95 = float(h.calibration.get("bg_p95", 0.55))
        nn_p05 = float(h.calibration.get("nn_p05", 0.45))
        nn_p25 = float(h.calibration.get("nn_p25", 0.60))

        # Score each candidate fine region using witness + top-5 concentration + centroid alignment.
        scored_regions: list[tuple[float, int, dict[str, Any]]] = []
        for r in sorted(candidate_r_set):
            if h.fine_counts[r] <= 0:
                continue
            hits = region_hits.get(r, [])
            c_cos = float(s_fine[r])
            if hits:
                max_u_cos = hits[0][0]
                top5_mean = float(np.mean([x[0] for x in hits[:5]]))
            else:
                med_uid = int(h.fine_medoids[r])
                max_u_cos = float(vec_bank.dot_rows(np.asarray([med_uid]), q_vec)[0]) if med_uid >= 0 else c_cos
                top5_mean = max_u_cos
            combined = 0.50 * max_u_cos + 0.30 * top5_mean + 0.20 * c_cos
            scored_regions.append(
                (
                    combined,
                    r,
                    {
                        "max_unit_cos": max_u_cos,
                        "top5_mean_cos": top5_mean,
                        "centroid_cos": c_cos,
                        "hits": hits,
                    },
                )
            )
        scored_regions.sort(key=lambda item: (-item[0], item[1]))
        chosen = scored_regions[:k_regions]
        chosen_r_ids = {r for _, r, _ in chosen}

        # Build structured RegionRecord facts (before optional LLM summary).
        raw_regions: list[dict[str, Any]] = []
        for rank_idx, (r_score, r, r_info) in enumerate(chosen, 1):
            cid = int(h.fine_to_coarse[r])
            hits = r_info["hits"]

            # Distinct matched documents in this region (ordered by best unit cos).
            matched_doc_best: dict[int, tuple[float, int]] = {}
            for sc, uid, did in hits:
                if did not in matched_doc_best or sc > matched_doc_best[did][0]:
                    matched_doc_best[did] = (sc, uid)

            # Fallback to latent region exemplars if a low-hit region needs representatives.
            if len(matched_doc_best) < max_representatives:
                for ex_uid in h.fine_exemplars[r].tolist():
                    if ex_uid < 0:
                        continue
                    did = int(self.unit_doc_idx[ex_uid])
                    if h.doc_active[did] and did not in matched_doc_best:
                        sc = float(vec_bank.dot_rows(np.asarray([ex_uid]), q_vec)[0])
                        matched_doc_best[did] = (sc, int(ex_uid))
                    if len(matched_doc_best) >= max_representatives:
                        break

            # Representative selection: top by score, ensuring any status-contrasting matched doc (withdrawn/superseded) is visible!
            ordered_docs = sorted(matched_doc_best.items(), key=lambda kv: (-kv[1][0], kv[0]))
            selected_docs = list(ordered_docs[:max_representatives])
            selected_ids = {d for d, _ in selected_docs}
            if len(ordered_docs) > max_representatives:
                has_non_active = any(
                    self.envelopes[d].status not in {"active", "recorded", "unspecified"}
                    for d, _ in selected_docs
                )
                if not has_non_active:
                    for d, pair in ordered_docs[max_representatives:]:
                        if self.envelopes[d].status not in {"active", "recorded", "unspecified"}:
                            selected_docs[-1] = (d, pair)
                            selected_ids = {x for x, _ in selected_docs}
                            break

            # Aggregate envelope stats over matched docs (plus resident region docs for region-wide doc count).
            primary_doc_ids = self._region_primary_docs[r]
            if primary_doc_ids:
                region_doc_set = set(primary_doc_ids) | set(matched_doc_best.keys())
            else:
                r_units = h.region_units(r)
                resident = np.unique(self.unit_doc_idx[r_units]).tolist() if len(r_units) else []
                region_doc_set = {int(d) for d in resident if h.doc_active[int(d)]} | set(matched_doc_best.keys())
            stat_docs = [self.envelopes[d] for d in (matched_doc_best.keys() if matched_doc_best else region_doc_set)]
            type_counts = dict(Counter(e.doc_type for e in stat_docs).most_common())
            status_counts = dict(Counter(e.status or "unspecified" for e in stat_docs).most_common())
            dated_vals = sorted({e.date for e in stat_docs if e.date})
            date_range = {
                "min": dated_vals[0] if dated_vals else "",
                "max": dated_vals[-1] if dated_vals else "",
                "count_dated": sum(1 for e in stat_docs if e.date),
            }

            representatives: list[dict[str, Any]] = []
            pointers: list[str] = []
            titles: list[str] = []
            for d, (sc, uid) in selected_docs:
                env = self.envelopes[d]
                sb = int(self.unit_start_byte[uid])
                eb = int(self.unit_end_byte[uid])
                ptr = self._format_pointer(env.doc_id, sb, eb)
                pointers.append(ptr)
                titles.append(env.title)
                representatives.append(
                    {
                        "doc_id": env.doc_id,
                        "title": env.title,
                        "type": env.doc_type,
                        "date": env.date,
                        "status": env.status,
                        "ref_no": env.ref_no,
                        "superseded_by": list(env.superseded_by),
                        "unit_idx": int(uid),
                        "unit_score": round(float(sc), 4),
                        "pointer": ptr,
                    }
                )

            # Adjacent sibling regions from latent region adjacency table.
            siblings: list[dict[str, Any]] = []
            for sib_r, sib_c in zip(h.fine_siblings[r].tolist(), h.fine_sibling_cos[r].tolist(), strict=True):
                if sib_r < 0 or sib_r in chosen_r_ids or h.fine_counts[sib_r] <= 0:
                    continue
                sib_docs = self._region_primary_docs[sib_r]
                sib_types = dict(Counter(self.envelopes[d].doc_type for d in sib_docs[:32]).most_common(2))
                siblings.append(
                    {
                        "region_id": f"R{sib_r:03d}",
                        "parent_region_id": f"C{int(h.fine_to_coarse[sib_r]):02d}",
                        "cosine": round(float(sib_c), 4),
                        "unit_count": int(h.fine_counts[sib_r]),
                        "types": sib_types,
                    }
                )

            # Coarse super-region label cue (dominant type of coarse children).
            coarse_docs_count = sum(
                len(self._region_primary_docs[fr])
                for fr in range(h.k_fine)
                if h.fine_to_coarse[fr] == cid and h.fine_counts[fr] > 0
            )
            coarse_label = f"Super-region C{cid:02d} ({int(h.coarse_counts[cid])} units, cos={float(s_coarse[cid]):.3f})"
            z_vs_bg = (r_info["max_unit_cos"] - bg_mean) / bg_std
            raw_regions.append(
                {
                    "region_id": f"R{r:03d}",
                    "parent_region_id": f"C{cid:02d}",
                    "rank": rank_idx,
                    "score": round(float(r_score), 4),
                    "label": "",
                    "coarse_label": coarse_label,
                    "counts": {
                        "matched_units": len(hits),
                        "matched_docs": len(matched_doc_best),
                        "region_units": int(h.fine_counts[r]),
                        "region_docs": len(region_doc_set),
                        "coarse_units": int(h.coarse_counts[cid]),
                        "coarse_docs": coarse_docs_count,
                    },
                    "descriptors": {
                        "max_unit_cos": round(float(r_info["max_unit_cos"]), 4),
                        "top5_mean_cos": round(float(r_info["top5_mean_cos"]), 4),
                        "centroid_cos": round(float(r_info["centroid_cos"]), 4),
                        "coarse_cos": round(float(s_coarse[cid]), 4),
                        "cohesion": round(float(h.fine_cohesion[r]), 4),
                        "dispersion": round(float(h.fine_dispersion[r]), 4),
                        "std_cos": round(float(h.fine_std_cos[r]), 4),
                        "min_cos": round(float(h.fine_min_cos[r]), 4),
                        "novelty_vs_corpus": round(float(h.fine_novelty[r]), 4),
                        "z_score_vs_bg": round(float(z_vs_bg), 2),
                    },
                    "types": type_counts,
                    "date_range": date_range,
                    "statuses": status_counts,
                    "titles": titles,
                    "representatives": representatives,
                    "pointers": pointers,
                    "sibling_regions": siblings[:2],
                }
            )

        # 3. Latent Absence Detection (coverage tier + query aspects + temporal + authority + withdrawal ledger).
        alignment_z = (best_unit_cos - bg_mean) / bg_std
        if best_unit_cos >= max(bg_p95, nn_p25) and alignment_z >= 2.0:
            coverage_tier = "strong"
        elif best_unit_cos >= max(bg_p90, nn_p05) and alignment_z >= 1.2:
            coverage_tier = "moderate"
        elif best_unit_cos >= (bg_mean + 0.5 * bg_std):
            coverage_tier = "weak"
        else:
            coverage_tier = "sparse_or_absent"

        absent_aspects: list[dict[str, Any]] = []
        outside_top_regions: list[dict[str, Any]] = []
        if len(aspects):
            # Score aspects against top-region sampled units, all fine centroids, and all active doc vectors.
            top_region_units = np.asarray(
                [uid for _, r, r_info in chosen for _, uid, _ in r_info["hits"][:32]], dtype=np.int64
            )
            top_region_vecs = vec_bank.take_rows(top_region_units) if len(top_region_units) else np.zeros((0, self.dim), dtype=np.float32)
            active_doc_mask = h.doc_active
            valid_fine_mask = h.fine_counts > 0
            aspect_floor = max(bg_p95, nn_p05)

            for a_text, a_vec in zip(aspects, aspect_vecs, strict=True):
                a_unit_top = float((top_region_vecs @ a_vec).max()) if len(top_region_vecs) else -1.0
                a_doc_all = np.where(active_doc_mask, doc_vecs_f32 @ a_vec, -2.0)
                best_d_idx = int(np.argmax(a_doc_all))
                best_d_cos = float(a_doc_all[best_d_idx])
                a_fine_all = np.where(valid_fine_mask, h.fine_centroids @ a_vec, -2.0)
                best_r_idx = int(np.argmax(a_fine_all))
                best_r_cos = float(a_fine_all[best_r_idx])
                max_all = max(a_unit_top, best_d_cos, best_r_cos)
                best_other_r = int(h.doc_primary_region[best_d_idx]) if best_d_cos >= best_r_cos else best_r_idx

                if max_all < aspect_floor or max_all < (best_unit_cos - 0.16):
                    absent_aspects.append(
                        {
                            "aspect": a_text,
                            "max_cos_top_regions": round(a_unit_top, 4),
                            "max_cos_all": round(max_all, 4),
                            "corpus_floor": round(aspect_floor, 4),
                        }
                    )
                elif best_other_r >= 0 and best_other_r not in chosen_r_ids and max_all >= (a_unit_top + 0.06):
                    env_other = self.envelopes[best_d_idx]
                    outside_top_regions.append(
                        {
                            "aspect": a_text,
                            "suggested_region": f"R{best_other_r:03d}",
                            "suggested_doc": env_other.title[:100],
                            "max_cos_outside": round(max_all, 4),
                            "max_cos_top_regions": round(a_unit_top, 4),
                        }
                    )

        # Temporal gaps from queried years vs returned region dates.
        temporal_gaps: list[str] = []
        queried_years = sorted(set(_YEAR_RE.findall(query_clean)))
        if queried_years:
            matched_years: set[str] = set()
            all_dates_seen: list[str] = []
            for rr in raw_regions:
                for rep in rr["representatives"]:
                    if rep.get("date"):
                        all_dates_seen.append(rep["date"])
                        matched_years.add(rep["date"][:4])
                dmin, dmax = rr["date_range"].get("min", ""), rr["date_range"].get("max", "")
                if dmin:
                    all_dates_seen.append(dmin)
                    matched_years.add(dmin[:4])
                if dmax:
                    all_dates_seen.append(dmax)
                    matched_years.add(dmax[:4])
            if all_dates_seen:
                d_lo, d_hi = min(all_dates_seen), max(all_dates_seen)
                for yr in queried_years:
                    if yr not in matched_years and not (d_lo[:4] <= yr <= d_hi[:4]):
                        temporal_gaps.append(
                            f"Query mentions {yr}, but matched regions span {d_lo}..{d_hi} with no {yr} document surfaced."
                        )

        # Authority / status gaps from region envelopes.
        authority_gaps = _authority_gap_messages(raw_regions)

        # Pin-scoped withdrawal ledger joint scoring (identifiers only, ZERO withdrawn text!).
        withdrawn_nearby: list[dict[str, Any]] = []
        if self.withdrawal_ledger:
            live_scores_sorted = np.sort(s_doc_live[h.doc_active])
            for w_doc_id, w_meta in sorted(self.withdrawal_ledger.items()):
                w_idx = int(w_meta["doc_idx"])
                if 0 <= w_idx < len(s_doc_raw):
                    w_score = float(s_doc_raw[w_idx])
                    better = int(len(live_scores_sorted) - np.searchsorted(live_scores_sorted, w_score, side="right"))
                    joint_rank = better + 1
                    if joint_rank <= 20:
                        withdrawn_nearby.append(
                            {
                                "doc_id": w_doc_id,
                                "title": str(w_meta.get("title", w_doc_id)),
                                "withdrawn_at_gen": int(w_meta["withdrawn_at_gen"]),
                                "rank": joint_rank,
                                "score": round(w_score, 4),
                            }
                        )
            withdrawn_nearby.sort(key=lambda item: (item["rank"], -item["score"], item["doc_id"]))

        notes: list[str] = []
        if coverage_tier in {"weak", "sparse_or_absent"}:
            notes.append(
                f"Low latent alignment (best_cos={best_unit_cos:.3f}, z={alignment_z:+.2f} vs bg p95={bg_p95:.3f}): "
                "query topic appears absent or sparsely covered near this neighborhood."
            )
        if not (absent_aspects or outside_top_regions or temporal_gaps or authority_gaps or withdrawn_nearby or notes):
            notes.append(
                "Matched regions show coherent latent support across query aspects; open pointers to verify exact clauses (OPEN_UNCALIBRATED)."
            )

        absence = AbsenceReport(
            coverage_tier=coverage_tier,
            alignment_z=round(float(alignment_z), 2),
            best_unit_cos=round(float(best_unit_cos), 4),
            corpus_bg_p95=round(float(bg_p95), 4),
            absent_aspects=absent_aspects,
            outside_top_regions=outside_top_regions,
            temporal_gaps=temporal_gaps,
            authority_gaps=authority_gaps,
            withdrawn_nearby=withdrawn_nearby,
            notes=notes,
        )

        # 4. Short summary & concise region labels (LLM optional; strictly latent-derived facts only).
        facts_for_summary = {
            "corpus_id": self.corpus_id,
            "query": query_clean,
            "regions": raw_regions,
            "absence": absence.to_dict(),
        }
        sum_res = render_summary(facts_for_summary, summarizer=summarizer)
        labels = sum_res["region_labels"]
        region_records = [
            RegionRecord(
                region_id=r["region_id"],
                parent_region_id=r["parent_region_id"],
                rank=r["rank"],
                score=r["score"],
                label=labels.get(r["region_id"], r["region_id"]),
                coarse_label=r["coarse_label"],
                counts=r["counts"],
                descriptors=r["descriptors"],
                types=r["types"],
                date_range=r["date_range"],
                statuses=r["statuses"],
                titles=r["titles"],
                representatives=r["representatives"],
                pointers=r["pointers"],
                sibling_regions=r["sibling_regions"],
            )
            for r in raw_regions
        ]

        total_ms = (monotonic() - t_start) * 1000.0
        stats = {
            "units_scored": units_scored,
            "units_total": active_unit_total,
            "docs_scored": active_doc_total,
            "docs_total": active_doc_total,
            "regions_total": int((h.fine_counts > 0).sum()),
            "coarse_regions_total": int((h.coarse_counts > 0).sum()),
            "encode_ms": round(encode_ms, 2),
            "llm_ms": round(float(sum_res.get("llm_ms", 0.0)), 2),
            "llm_model": sum_res.get("llm_model"),
            "latency_ms": round(total_ms, 2),
        }
        if "llm_error" in sum_res:
            stats["llm_error"] = sum_res["llm_error"]

        rendered_text = self._render_orientation_text(
            query=query_clean,
            bank_label=active_bank_label,
            scan_mode=effective_scan,
            summary=sum_res["summary"],
            regions=region_records,
            absence=absence,
            stats=stats,
        )
        return OrientationMap(
            query=query_clean,
            corpus_id=self.corpus_id,
            version_pin=self.pin,
            generation=self.generation,
            encoder=self.encoder_name,
            bank=active_bank_label,
            scan_mode=effective_scan,
            text=rendered_text,
            summary=sum_res["summary"],
            regions=region_records,
            absence=absence,
            stats=stats,
        )

    def _render_orientation_text(
        self,
        *,
        query: str,
        bank_label: str,
        scan_mode: str,
        summary: str,
        regions: list[RegionRecord],
        absence: AbsenceReport,
        stats: dict[str, Any],
    ) -> str:
        lines = [
            f"ATLAS ORIENTATION MAP | corpus={self.corpus_id} | pin={self.pin[:12]} (gen={self.generation}) | "
            f"encoder={self.encoder_name} | bank={bank_label} | scan={scan_mode}",
            f"Query: {query}",
            f"Summary: {summary}",
            "",
            f"Regions ({len(regions)} of {stats['regions_total']} active fine regions / "
            f"{stats['coarse_regions_total']} super-regions):",
        ]
        for r in regions:
            d = r.descriptors
            c = r.counts
            types_str = ", ".join(f"{k} ({v})" for k, v in list(r.types.items())[:4]) or "unspecified"
            status_str = ", ".join(f"{k} ({v})" for k, v in list(r.statuses.items())[:4]) or "unspecified"
            dmin, dmax = r.date_range.get("min", ""), r.date_range.get("max", "")
            date_str = f"{dmin}..{dmax}" if (dmin and dmax and dmin != dmax) else (dmin or "undated")
            lines.append(
                f"{r.rank}. [{r.region_id} / {r.parent_region_id}] {r.label} "
                f"(score={r.score:.3f}, max_cos={d['max_unit_cos']:.3f}, centroid={d['centroid_cos']:.3f}, "
                f"cohesion={d['cohesion']:.2f}, spread={d['dispersion']:.2f})"
            )
            lines.append(
                f"   Counts: {c['matched_units']} matched / {c['region_units']} region units | "
                f"{c['matched_docs']} matched / {c['region_docs']} region docs"
            )
            lines.append(f"   Types: {types_str} | Dates: {date_str} | Status: {status_str}")
            for rep in r.representatives:
                ref_part = f" [{rep['ref_no']}]" if rep.get("ref_no") else ""
                sup_part = f", superseded_by={','.join(rep['superseded_by'][:2])}" if rep.get("superseded_by") else ""
                lines.append(
                    f"   - {rep['title']}{ref_part} ({rep['type']}, {rep['date'] or 'undated'}, "
                    f"{rep['status']}{sup_part}, cos={rep['unit_score']:.3f}) -> {rep['pointer']}"
                )
            if r.sibling_regions:
                sib_str = ", ".join(f"{s['region_id']} (cos={s['cosine']:.2f})" for s in r.sibling_regions)
                lines.append(f"   Adjacent unexplored: {sib_str}")

        lines.append("")
        lines.append(f"Absence & Coverage Gaps ({absence.epistemic_status}):")
        lines.append(
            f"- Alignment: {absence.coverage_tier} (best_cos={absence.best_unit_cos:.3f}, "
            f"z={absence.alignment_z:+.2f} vs corpus bg p95={absence.corpus_bg_p95:.3f})"
        )
        for item in absence.withdrawn_nearby:
            lines.append(
                f"- Withdrawn nearby (ID only): {item['doc_id']} ({item['title']}, "
                f"withdrawn_at_gen={item['withdrawn_at_gen']}, joint_rank={item['rank']}, cos={item['score']:.3f})"
            )
        for msg in absence.authority_gaps:
            lines.append(f"- Authority gap: {msg}")
        for msg in absence.temporal_gaps:
            lines.append(f"- Temporal gap: {msg}")
        for asp in absence.absent_aspects:
            lines.append(
                f"- Weakly covered aspect: '{asp['aspect']}' (max_cos={asp['max_cos_all']:.3f} < floor={asp['corpus_floor']:.3f})"
            )
        for out in absence.outside_top_regions:
            lines.append(
                f"- Aspect outside top regions: '{out['aspect']}' aligns stronger in {out['suggested_region']} "
                f"({out['suggested_doc']}, cos={out['max_cos_outside']:.3f} vs {out['max_cos_top_regions']:.3f})"
            )
        for note in absence.notes:
            lines.append(f"- Note: {note}")
        return "\n".join(lines)

    def update(
        self,
        *,
        add: Iterable[Any] | None = None,
        remove: Iterable[str] | None = None,
        expected_pin: str | None = None,
        event: str | None = None,
        recluster_fraction: float = 0.25,
    ) -> "Atlas":
        """Apply a versioned latent update (add and/or remove documents) with expected-parent CAS."""
        check_ram_guard(declared_additional_gb=2.0, admission=True)
        t0 = monotonic()
        expected = self.pin if expected_pin is None else expected_pin
        remove_ids = list(dict.fromkeys(str(x) for x in (remove or ())))
        add_raw = _normalize_doc_inputs(add or (), corpus_kind=self.corpus_kind)
        if not remove_ids and not add_raw:
            raise ValueError("update() requires at least one document in 'add' or 'remove'")

        # Check live head early before spending encoding work (authoritative CAS check still runs in BEGIN IMMEDIATE).
        live_pin, _ = _read_manifest(self.db_path, pin=None)
        if live_pin != expected:
            raise StalePinError(f"Expected parent pin {expected!r}, live head is {live_pin!r}")

        new_gen = self.generation + 1
        new_envelopes = list(self.envelopes)
        new_ledger = dict(self.withdrawal_ledger)
        removed_doc_indices: list[int] = []
        added_doc_indices: list[int] = []

        # Validate removals and record them in the pin-scoped withdrawal ledger.
        add_doc_ids = {r["doc_id"] for r in add_raw}
        if len(add_doc_ids) != len(add_raw):
            raise ValueError("Duplicate doc_ids inside update(add=...)")
        for doc_id in remove_ids:
            env = self.env_by_doc_id.get(doc_id)
            if env is None or not self.hierarchy.doc_active[env.doc_idx]:
                raise UnavailablePointerError(f"Cannot remove inactive or unknown document: {doc_id!r}")
            removed_doc_indices.append(env.doc_idx)
            if doc_id not in add_doc_ids:
                new_ledger[doc_id] = {
                    "doc_id": doc_id,
                    "doc_idx": env.doc_idx,
                    "title": env.title,
                    "doc_type": env.doc_type,
                    "date": env.date,
                    "sha256": env.sha256,
                    "withdrawn_at_gen": new_gen,
                    "last_active_pin": self.pin,
                }

        # Replacing an already-active doc_id via `add` retires the old version cleanly first.
        for row in add_raw:
            did = row["doc_id"]
            if did in self.env_by_doc_id and did not in remove_ids:
                old_env = self.env_by_doc_id[did]
                removed_doc_indices.append(old_env.doc_idx)
            # Restoring a withdrawn doc removes it from the active withdrawal ledger under the new pin.
            new_ledger.pop(did, None)

        segments = [dict(s) for s in self.manifest["segments"]]
        u_doc_idx = self.unit_doc_idx
        u_sb = self.unit_start_byte
        u_eb = self.unit_end_byte
        bank_iso = self.bank_isolated
        bank_late = self.bank_late

        delta_dir_created: Path | None = None
        if add_raw:
            start_doc_idx = len(new_envelopes)
            start_unit_idx = len(bank_iso)
            delta_name = f"delta_g{new_gen:04d}_{json_sha256([r['doc_id'] for r in add_raw])[:8]}_{secrets.token_hex(3)}"
            delta_dir = self.atlas_dir / "deltas" / delta_name
            delta_dir_created = delta_dir
            obsoleted_rfcs = (
                detect_obsoleted_rfcs([r["text"] for r in add_raw]) if self.corpus_kind == "rfc" else set()
            )
            seg_meta, added_envs, d_udoc, d_usb, d_ueb = _stage_and_encode_segment(
                delta_dir,
                add_raw,
                corpus_kind=self.corpus_kind,
                encoder=self.encoder,
                encode_late=(bank_late is not None),
                start_doc_idx=start_doc_idx,
                start_unit_idx=start_unit_idx,
                source_bank_name=delta_name,
                obsoleted_rfcs=obsoleted_rfcs,
            )
            for key in ("docs_bin_path", "unit_index_path", "vectors_path", "late_vectors_path"):
                if seg_meta.get(key):
                    seg_meta[key] = _store_rel_or_abs(self.atlas_dir, Path(seg_meta[key]))
            segments.append(seg_meta)
            new_envelopes.extend(added_envs)
            added_doc_indices.extend(e.doc_idx for e in added_envs)
            u_doc_idx = np.concatenate([u_doc_idx, d_udoc])
            u_sb = np.concatenate([u_sb, d_usb])
            u_eb = np.concatenate([u_eb, d_ueb])

            vec_paths = [_resolve_segment_path(self.atlas_dir, s["vectors_path"]) for s in segments]
            bank_iso = SegmentedVectorBank.from_paths(vec_paths, dim=self.dim)
            if bank_late is not None and all(s.get("late_vectors_path") for s in segments):
                late_paths = [_resolve_segment_path(self.atlas_dir, s["late_vectors_path"]) for s in segments]
                bank_late = SegmentedVectorBank.from_paths(late_paths, dim=self.dim)

        doc_unit_starts = np.asarray([e.unit_start for e in new_envelopes], dtype=np.int32)
        doc_unit_ends = np.asarray([e.unit_end for e in new_envelopes], dtype=np.int32)
        primary_bank = bank_late if (self.default_bank == "late" and bank_late is not None) else bank_iso

        new_hierarchy = incremental_update_hierarchy(
            prev=self.hierarchy,
            bank=primary_bank,
            unit_doc_idx=u_doc_idx,
            doc_unit_starts=doc_unit_starts,
            doc_unit_ends=doc_unit_ends,
            removed_doc_indices=removed_doc_indices,
            added_doc_indices=added_doc_indices,
            recluster_fraction=recluster_fraction,
        )

        final_envelopes = [
            DocumentEnvelope(
                **{
                    **e.to_dict(),
                    "superseded_by": e.superseded_by,
                    "primary_region": int(new_hierarchy.doc_primary_region[e.doc_idx]),
                    "coarse_region": int(new_hierarchy.fine_to_coarse[new_hierarchy.doc_primary_region[e.doc_idx]])
                    if new_hierarchy.doc_primary_region[e.doc_idx] >= 0
                    else -1,
                }
            )
            for e in new_envelopes
        ]

        ev_label = event or f"update(+{len(added_doc_indices)}/-{len(removed_doc_indices)})"
        try:
            return self._finalize_commit(
                out_path=self.atlas_dir,
                expected_parent=expected,
                generation=new_gen,
                event=ev_label,
                corpus_id=self.corpus_id,
                corpus_kind=self.corpus_kind,
                source_origin=str(self.manifest["source_origin"]),
                encoder_name=self.encoder_name,
                dim=self.dim,
                default_bank=self.default_bank,
                segments=segments,
                hierarchy=new_hierarchy,
                envelopes=final_envelopes,
                withdrawal_ledger=new_ledger,
                unit_doc_idx=u_doc_idx,
                unit_start_byte=u_sb,
                unit_end_byte=u_eb,
                bank_isolated=bank_iso,
                bank_late=bank_late,
                encoder_obj=self._encoder,
                device=self.device,
                build_wall_s=round(monotonic() - t0, 3),
            )
        except Exception:
            if delta_dir_created is not None:
                if bank_iso is not self.bank_isolated:
                    bank_iso.close()
                if bank_late is not None and bank_late is not self.bank_late:
                    bank_late.close()
                shutil.rmtree(delta_dir_created, ignore_errors=True)
            raise


# ---------------------------------------------------------------------------
# Top-level module API matching the canonical specification:
# build, load, map, open (and open_pointer), update
# ---------------------------------------------------------------------------

def build(source: str | Path | Any, out_dir: str | Path, **kwargs: Any) -> Atlas:
    return Atlas.build(source, out_dir, **kwargs)


def load(atlas_dir: str | Path, **kwargs: Any) -> Atlas:
    return Atlas.load(atlas_dir, **kwargs)


def _as_atlas(atlas_or_dir: Atlas | str | Path) -> Atlas:
    return atlas_or_dir if isinstance(atlas_or_dir, Atlas) else Atlas.load(atlas_or_dir)


def map_query(atlas_or_dir: Atlas | str | Path, query: str, k_regions: int = 5, **kwargs: Any) -> OrientationMap:
    return _as_atlas(atlas_or_dir).map(query, k_regions=k_regions, **kwargs)


def open_pointer(atlas_or_dir: Atlas | str | Path, pointer: str | dict[str, Any], **kwargs: Any) -> OpenedSpan:
    return _as_atlas(atlas_or_dir).open(pointer, **kwargs)


def update(atlas_or_dir: Atlas | str | Path, **kwargs: Any) -> Atlas:
    return _as_atlas(atlas_or_dir).update(**kwargs)
