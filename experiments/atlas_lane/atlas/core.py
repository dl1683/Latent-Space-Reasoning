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
import io
import json
import os
from pathlib import Path
import re
import secrets
import shutil
import sqlite3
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
    detect_obsoleted_rfcs_map,
    load_icici_catalog,
)
from .hierarchy import (
    LatentHierarchy,
    MAX_K_FINE,
    SegmentedVectorBank,
    build_hierarchy,
    incremental_update_hierarchy,
)
from .safety import (
    allowed_path,
    allowed_title,
    atomic_write_bytes,
    atomic_write_json,
    atomic_write_npy,
    atomic_write_npz,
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
    read_verified_bytes,
    utc_now,
)
from .summarize import render_multi_summary, render_summary

SCHEMA_VERSION = 1
ENC_FULL_ROOT = Path("C:/Users/devan/lsr_atlas_data/enc_full")
PRECOMPUTE_MANIFEST = Path(__file__).resolve().parents[1] / "precompute" / "MANIFEST.json"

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
_RFC_NUM_RE = re.compile(r"\bRFC\s*(\d{3,5})\b", re.I)
_STOPWORDS = {
    "the", "a", "an", "of", "to", "in", "on", "for", "by", "at", "from", "with", "is", "are",
    "was", "were", "be", "been", "being", "what", "which", "who", "whom", "whose", "where",
    "when", "why", "how", "does", "do", "did", "can", "could", "should", "would", "must",
    "may", "might", "that", "this", "these", "those", "there", "their", "its", "any", "all",
    "about", "into", "over", "each", "other", "if", "then", "than", "not", "no", "has", "have",
}
_POINTER_URI_RE = re.compile(r"^atlas://([^/@]+)@([0-9a-fA-F]+)/(.+?)(?:#(\d+)[–-](\d+))?$")
_POINTER_SHORT_RE = re.compile(r"^(.+?)@(\d+)[–-](\d+)$")
_HEX_PIN_RE = re.compile(r"^[0-9a-fA-F]{8,64}$")


class AtlasError(RuntimeError):
    """Base error for Atlas Library v1."""


class StalePinError(AtlasError):
    """Raised when an update or build fails expected-parent CAS."""


class UnavailablePointerError(LookupError):
    """Raised when a requested pointer is missing, excluded, or withdrawn at the requested pin."""


class IntegrityError(AtlasError):
    """Raised when persisted artifacts or source bytes fail cryptographic verification."""


@dataclass(frozen=True)
class OpenedSpan:
    pointer: str
    pointer_uri: str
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
    coarse_organization: dict[str, Any]
    counts: dict[str, int]
    descriptors: dict[str, float]
    types: dict[str, int]
    date_range: dict[str, Any]
    statuses: dict[str, int]
    titles: list[str]
    representatives: list[dict[str, Any]]
    pointers: list[str]
    authority_witnesses: list[dict[str, Any]]
    status_contrasts: list[dict[str, Any]]
    sibling_regions: list[dict[str, Any]]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class AbsenceReport:
    coverage_tier: str
    gap_confidence: str
    confidence_score: float
    alignment_z: float
    best_unit_cos: float
    corpus_bg_p95: float
    absent_aspects: list[dict[str, Any]]
    outside_top_regions: list[dict[str, Any]]
    temporal_gaps: list[str]
    authority_gaps: list[str]
    withdrawn_nearby: list[dict[str, Any]]
    notes: list[str]
    aspect_scope: str = "scored_top_regions_plus_all_doc_vecs_and_fine_centroids"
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


@dataclass(frozen=True)
class MultiOrientationMap:
    """Combined orientation brief over several query phrasings produced in ONE cheap call."""

    queries: list[str]
    corpus_id: str
    version_pin: str
    generation: int
    encoder: str
    bank: str
    scan_mode: str
    text: str
    summary: str
    maps: list[OrientationMap]
    consensus_regions: list[dict[str, Any]]
    coarse_overview: list[dict[str, Any]]
    absence_summary: dict[str, Any]
    map_cost: dict[str, Any]
    stats: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "queries": list(self.queries),
            "corpus_id": self.corpus_id,
            "version_pin": self.version_pin,
            "generation": self.generation,
            "encoder": self.encoder,
            "bank": self.bank,
            "scan_mode": self.scan_mode,
            "text": self.text,
            "summary": self.summary,
            "maps": [m.to_dict() for m in self.maps],
            "consensus_regions": list(self.consensus_regions),
            "coarse_overview": list(self.coarse_overview),
            "absence_summary": dict(self.absence_summary),
            "map_cost": dict(self.map_cost),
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


def _extract_query_aspects(query: str, max_aspects: int = 5) -> list[str]:
    """Deterministically decompose a natural-language query into salient aspect phrases."""
    q_clean = clean_whitespace(query, 400)
    if not q_clean:
        return []
    q_norm = q_clean.casefold()
    candidates: list[str] = []
    seen: set[str] = {q_norm}

    for part in _ASPECT_SPLIT_RE.split(q_clean):
        phrase = clean_whitespace(part.strip(" \t\r\n\"'()[]{}:.-"), 120)
        words = [w for w in re.findall(r"[A-Za-z0-9_./-]+", phrase.casefold()) if w not in _STOPWORDS and len(w) >= 2]
        if len(words) >= 2 and phrase.casefold() not in seen:
            seen.add(phrase.casefold())
            candidates.append(phrase)

    for m in _CODE_TOKEN_RE.finditer(q_clean):
        tok = clean_whitespace(m.group(0), 64)
        if tok.casefold() not in seen and len(tok) >= 4:
            seen.add(tok.casefold())
            candidates.append(tok)

    return candidates[:max_aspects]


def _validate_doc_admission(
    *,
    doc_id: str,
    title: str,
    source: str,
    text: str | None = None,
    extra_fields: Sequence[str] = (),
) -> None:
    """Single uniform admission policy applied to every ingestion and update route."""
    if not doc_id or not doc_id.strip():
        raise ValueError("Document requires a non-empty doc_id")
    if not allowed_path(Path(doc_id)):
        raise ValueError(f"Excluded document id: {doc_id!r}")
    if source and not allowed_path(Path(source)):
        raise ValueError(f"Excluded document source provenance: {source!r}")
    if not allowed_title(title):
        raise ValueError(f"Excluded document title: {title!r}")
    for val in (doc_id, title, source, *extra_fields):
        if val:
            check_text_safe(str(val), label=f"metadata:{doc_id}")
    if text is not None:
        check_text_safe(text, label=f"body:{doc_id}")


def _validate_unit_vectors(arr: np.ndarray, expected_rows: int, dim: int, label: str) -> np.ndarray:
    arr = np.asarray(arr, dtype=np.float32)
    if arr.shape != (expected_rows, dim):
        raise IntegrityError(f"{label}: expected shape ({expected_rows}, {dim}), got {arr.shape}")
    if not np.isfinite(arr).all():
        raise IntegrityError(f"{label}: non-finite vector entries")
    norms = np.linalg.norm(arr, axis=1)
    if expected_rows > 0 and (float(norms.min()) < 0.90 or float(norms.max()) > 1.10):
        raise IntegrityError(
            f"{label}: unit vector norms out of range [{float(norms.min()):.4f}, {float(norms.max()):.4f}]"
        )
    return arr.astype(np.float16)


def _init_db(db_path: Path) -> None:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(str(db_path), timeout=30)) as conn:
        conn.isolation_level = None
        conn.execute("PRAGMA busy_timeout = 30000")
        conn.execute("BEGIN IMMEDIATE")
        try:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS version (
                    pin TEXT PRIMARY KEY,
                    generation INTEGER UNIQUE NOT NULL,
                    parent_pin TEXT,
                    created_utc TEXT NOT NULL,
                    event TEXT NOT NULL,
                    manifest_json BLOB NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS head (
                    singleton INTEGER PRIMARY KEY CHECK (singleton = 1),
                    pin TEXT
                )
                """
            )
            conn.execute("INSERT OR IGNORE INTO head(singleton, pin) VALUES (1, NULL)")
            conn.execute("COMMIT")
        except Exception:
            conn.execute("ROLLBACK")
            raise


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
            if not isinstance(pin, str) or not _HEX_PIN_RE.fullmatch(pin):
                raise ValueError(f"Invalid version pin format (expected 8..64 hex chars): {pin!r}")
            pin_norm = pin.lower()
            vrow = conn.execute("SELECT pin, manifest_json FROM version WHERE pin = ?", (pin_norm,)).fetchone()
            if vrow is not None:
                resolved_pin, payload_row = str(vrow[0]), vrow[1]
                vrow = (payload_row,)
            else:
                matches = conn.execute(
                    "SELECT pin, manifest_json FROM version WHERE pin LIKE ?", (pin_norm + "%",)
                ).fetchall()
                if len(matches) == 1:
                    resolved_pin, payload_row = str(matches[0][0]), matches[0][1]
                    vrow = (payload_row,)
                elif len(matches) > 1:
                    raise ValueError(f"Ambiguous version pin prefix {pin!r} ({len(matches)} matches)")
                else:
                    resolved_pin = pin_norm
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


def _normalize_doc_inputs(items: Iterable[Any], *, reject_empty: bool = False) -> list[dict[str, Any]]:
    """Normalize Documents, file Paths, or dicts into uniform, uniformly admitted doc records."""
    raw_docs: list[dict[str, Any]] = []
    for item in items:
        if isinstance(item, (str, Path)):
            p = checked_path(Path(item), must_exist=True)
            text = p.read_bytes().decode("utf-8-sig")
            if not text.strip():
                if reject_empty:
                    raise ValueError(f"Empty document text not allowed for {p}")
                continue
            _validate_doc_admission(doc_id=p.name, title=p.stem, source=str(p), text=text)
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
            source = str(item.get("source") or doc_id)
            doc_type = str(item.get("doc_type") or item.get("type") or "")
            date = str(item.get("date") or "")
            status = str(item.get("status") or "")
            ref_no = str(item.get("ref_no") or "")
            if not doc_id or not text.strip():
                raise ValueError("Added document dict requires non-empty 'doc_id'/'id' and 'text'")
            _validate_doc_admission(
                doc_id=doc_id,
                title=title,
                source=source,
                text=text,
                extra_fields=(doc_type, date, status, ref_no),
            )
            raw_docs.append(
                {
                    "doc_id": doc_id,
                    "title": title,
                    "text": text,
                    "source": source,
                    "doc_type": doc_type,
                    "date": date,
                    "status": status,
                    "ref_no": ref_no,
                    "turn_spans": tuple(item.get("turn_spans") or ()),
                }
            )
        elif hasattr(item, "id") and hasattr(item, "text"):
            doc_id = str(item.id)
            text = str(item.text)
            title = str(getattr(item, "title", "") or doc_id)
            source = str(getattr(item, "source", "") or doc_id)
            if not text.strip():
                if reject_empty:
                    raise ValueError(f"Empty document text not allowed for {doc_id!r}")
                continue
            _validate_doc_admission(doc_id=doc_id, title=title, source=source, text=text)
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

    # Case 1: RFC publications.sqlite3 file or directory containing it.
    sqlite_candidate = (
        directory if directory.is_file() and directory.suffix == ".sqlite3" else (directory / "publications.sqlite3")
    )
    if sqlite_candidate.is_file() and (
        directory.is_file() or rfc_pin is not None or not (directory / "SOURCES.json").is_file()
    ):
        sqlite_file = checked_path(sqlite_candidate, directory if directory.is_dir() else None, must_exist=True)
        with closing(sqlite3.connect(f"{sqlite_file.as_uri()}?mode=ro", uri=True)) as conn:
            if rfc_pin is None:
                pin = conn.execute("SELECT pin FROM head WHERE singleton = 1").fetchone()[0]
            else:
                pin = rfc_pin
                receipt_path = sqlite_file.parent / "receipt.json"
                if receipt_path.is_file():
                    receipt = read_json(receipt_path)
                    by_label = {row["label"]: row["pin"] for row in receipt.get("pins", [])}
                    pin = by_label.get(rfc_pin, rfc_pin)
            row = conn.execute("SELECT payload FROM publication WHERE pin = ?", (pin,)).fetchone()
            if row is None:
                raise LookupError(f"Unknown RFC publication pin: {pin}")
            payload_bytes = bytes(row[0])
            if bytes_sha256(payload_bytes) != pin:
                raise IntegrityError(f"RFC publication pin digest mismatch: {pin}")
            pub = json.loads(payload_bytes)
            docs: list[dict[str, Any]] = []
            for source_id, meta in sorted(pub["active"].items()):
                title = str(meta["source"])
                src_label = f"{sqlite_file.name}@{pin[:12]}#{source_id}"
                # Enforce admission metadata check BEFORE fetching body bytes.
                _validate_doc_admission(doc_id=source_id, title=title, source=src_label, text=None)
                body = bytes(conn.execute("SELECT body FROM object WHERE sha = ?", (meta["sha256"],)).fetchone()[0])
                if bytes_sha256(body) != meta["sha256"] or len(body) != int(meta["bytes"]):
                    raise IntegrityError(f"RFC archive digest mismatch for {source_id}")
                text = body.decode("utf-8")
                _validate_doc_admission(doc_id=source_id, title=title, source=src_label, text=text)
                docs.append(
                    {
                        "doc_id": source_id,
                        "title": title,
                        "text": text,
                        "source": src_label,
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
            title = str(meta["source"])
            _validate_doc_admission(doc_id=key, title=title, source=f"{key}.txt", text=None)
            path = checked_path(directory / f"{key}.txt", directory, must_exist=True)
            raw = path.read_bytes()
            if bytes_sha256(raw) != meta["sha256"] or len(raw) != int(meta["bytes"]):
                raise IntegrityError(f"RFC source hash mismatch for {key}")
            text = raw.decode("utf-8")
            _validate_doc_admission(doc_id=key, title=title, source=path.relative_to(directory).as_posix(), text=text)
            docs.append(
                {
                    "doc_id": key,
                    "title": title,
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
                if not text.strip():
                    continue
                rel = resolved.relative_to(directory).as_posix()
                _validate_doc_admission(doc_id=rel, title=resolved.stem, source=rel, text=text)
            except (ValueError, UnicodeError, OSError):
                continue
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
    obsoleted_rfcs: dict[str, list[str]] | set[str],
    require_all_nonempty: bool = False,
) -> tuple[dict[str, Any], list[DocumentEnvelope], np.ndarray, np.ndarray, np.ndarray]:
    """Write immutable fsynced segment (docs.bin, unit_index.npz, vectors.npy[, late_vectors.npy])."""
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
            if require_all_nonempty:
                raise ValueError(f"Document {row['doc_id']!r} produced zero indexable units")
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
    atomic_write_npz(
        unit_index_path,
        doc_idx=arr_doc_idx,
        start_byte=arr_start_byte,
        end_byte=arr_end_byte,
    )

    vecs_f16 = _validate_unit_vectors(
        encoder.encode_units(unit_texts), len(unit_texts), encoder.dim, "isolated_vectors"
    )
    atomic_write_npy(vectors_path, vecs_f16)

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
        late_f16 = _validate_unit_vectors(
            np.concatenate(late_blocks, axis=0), len(unit_texts), encoder.dim, "late_vectors"
        )
        atomic_write_npy(late_path, late_f16)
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
        bank_isolated: SegmentedVectorBank | None,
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
        self._closed = False

        self.hierarchy = hierarchy
        self.envelopes = envelopes
        self.env_by_doc_id: dict[str, DocumentEnvelope] = {}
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
        self._coarse_primary_docs: list[list[int]] = [[] for _ in range(hierarchy.k_coarse)]
        for env in envelopes:
            r = int(hierarchy.doc_primary_region[env.doc_idx])
            if hierarchy.doc_active[env.doc_idx] and 0 <= r < hierarchy.k_fine:
                self._region_primary_docs[r].append(env.doc_idx)
                cid = int(hierarchy.fine_to_coarse[r])
                if 0 <= cid < hierarchy.k_coarse:
                    self._coarse_primary_docs[cid].append(env.doc_idx)
        self._coarse_org_cache: dict[int, dict[str, Any]] = {}

    @property
    def encoder(self) -> BaseEncoder:
        if self._encoder is None:
            self._encoder = make_encoder(self.encoder_name, device=self.device, dim=self.dim)
        return self._encoder

    def set_encoder(self, encoder: BaseEncoder | Callable, *, dim: int | None = None) -> None:
        self._encoder = make_encoder(
            self.encoder_name, device=self.device, custom_encoder=encoder, dim=dim or self.dim
        )

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        for mm in self._blob_mmaps.values():
            raw_mm = getattr(mm, "_mmap", None)
            if raw_mm is not None:
                try:
                    raw_mm.close()
                except Exception:
                    pass
        self._blob_mmaps.clear()
        if self.bank_isolated is not None:
            self.bank_isolated.close()
        if self.bank_late is not None:
            self.bank_late.close()

    def __enter__(self) -> "Atlas":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def _require_open(self) -> None:
        if self._closed:
            raise RuntimeError("Atlas handle is closed")

    def _get_blob(self, seg_name: str) -> np.memmap:
        self._require_open()
        cached = self._blob_mmaps.get(seg_name)
        if cached is not None:
            return cached
        seg = self._segments_by_name[seg_name]
        path = checked_path(_resolve_segment_path(self.atlas_dir, seg["docs_bin_path"]), must_exist=True)
        mm = np.memmap(path, dtype=np.uint8, mode="r")
        self._blob_mmaps[seg_name] = mm
        return mm

    def verify(self, *, check_source_blobs: bool = True) -> dict[str, Any]:
        """Cryptographically verify the committed manifest, snapshot bytes, and all pinned banks."""
        pin_check, manifest_check = _read_manifest(self.db_path, self.pin)
        if pin_check != self.pin or manifest_check != self.manifest:
            raise IntegrityError("Live atlas state diverges from committed manifest")
        snap_dir = self.atlas_dir / "snapshots" / manifest_check["snapshot_id"]
        lat_raw = read_verified_bytes(
            checked_path(snap_dir / "latent.npz", self.atlas_dir, must_exist=True),
            manifest_check["latent_sha256"],
        )
        env_raw = read_verified_bytes(
            checked_path(snap_dir / "envelopes.json", self.atlas_dir, must_exist=True),
            manifest_check["envelopes_sha256"],
        )
        lat_obj = LatentHierarchy.load_bytes(lat_raw)
        env_obj = json.loads(env_raw.decode("utf-8"))
        for seg in manifest_check["segments"]:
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
        return {
            "verified": True,
            "corpus_id": str(manifest_check["corpus_id"]),
            "pin": pin_check,
            "generation": int(manifest_check["generation"]),
            "active_docs": int(lat_obj.doc_active.sum()),
            "active_units": int(lat_obj.fine_counts.sum()),
            "envelope_records": len(env_obj["documents"]),
            "segments": len(manifest_check["segments"]),
        }

    def history(self) -> list[dict[str, Any]]:
        """Return the authenticated append-only version history from atlas.sqlite3."""
        with closing(_connect_db(self.db_path, write=False)) as conn:
            rows = conn.execute(
                "SELECT generation, pin, parent_pin, created_utc, event, manifest_json FROM version ORDER BY generation ASC"
            ).fetchall()
        out: list[dict[str, Any]] = []
        for gen_col, pin_col, parent_col, created_col, event_col, raw_payload in rows:
            payload = bytes(raw_payload)
            pin_str = str(pin_col)
            if bytes_sha256(payload) != pin_str:
                raise IntegrityError(f"History manifest SHA-256 mismatch for pin {pin_str}")
            manifest = json.loads(payload.decode("utf-8"))
            if (
                int(manifest.get("generation", -1)) != int(gen_col)
                or manifest.get("parent_pin") != (str(parent_col) if parent_col is not None else None)
                or str(manifest.get("created_utc", "")) != str(created_col)
                or str(manifest.get("event", "")) != str(event_col)
            ):
                raise IntegrityError(f"History row columns disagree with signed manifest for pin {pin_str}")
            out.append(
                {
                    "generation": int(manifest["generation"]),
                    "pin": pin_str,
                    "parent_pin": manifest.get("parent_pin"),
                    "created_utc": str(manifest["created_utc"]),
                    "event": str(manifest["event"]),
                }
            )
        return out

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
            "has_late_bank": bool(self.manifest.get("has_late_bank", self.bank_late is not None)),
            "active_docs": int(h.doc_active.sum()),
            "excluded_docs": int(h.doc_excluded.sum()),
            "withdrawn_docs": len(self.withdrawal_ledger),
            "active_units": int(h.fine_counts.sum()),
            "total_units": int(self.manifest["total_units"]),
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
        verify_vectors: bool = True,
        load_vectors: bool = True,
        verify_source_blobs: bool = False,
        encoder: BaseEncoder | Callable | None = None,
        device: str = "cpu",
    ) -> "Atlas":
        """Load a persisted Atlas from disk using single-open verified reads for snapshot state."""
        atlas_path = checked_path(Path(atlas_dir), must_exist=True)
        db_path = checked_path(atlas_path / "atlas.sqlite3", atlas_path, must_exist=True)
        resolved_pin, manifest = _read_manifest(db_path, pin=pin)
        if int(manifest.get("schema_version", 0)) != SCHEMA_VERSION:
            raise IntegrityError(f"Unsupported atlas schema version: {manifest.get('schema_version')}")

        snap_dir = atlas_path / "snapshots" / manifest["snapshot_id"]
        lat_path = checked_path(snap_dir / "latent.npz", atlas_path, must_exist=True)
        env_path = checked_path(snap_dir / "envelopes.json", atlas_path, must_exist=True)
        try:
            lat_raw = read_verified_bytes(lat_path, manifest["latent_sha256"] if verify_hashes else None)
            env_raw = read_verified_bytes(env_path, manifest["envelopes_sha256"] if verify_hashes else None)
        except ValueError as exc:
            raise IntegrityError(str(exc)) from exc

        hierarchy = LatentHierarchy.load_bytes(lat_raw)
        env_payload = json.loads(env_raw.decode("utf-8"))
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
            upath = checked_path(_resolve_segment_path(atlas_path, seg["unit_index_path"]), must_exist=True)
            try:
                u_raw = read_verified_bytes(upath, seg["unit_index_sha256"] if verify_hashes else None)
            except ValueError as exc:
                raise IntegrityError(f"Tampered unit_index file: {upath}") from exc
            with np.load(io.BytesIO(u_raw), allow_pickle=False) as uz:
                u_doc_parts.append(uz["doc_idx"].astype(np.int32))
                u_sb_parts.append(uz["start_byte"].astype(np.int32))
                u_eb_parts.append(uz["end_byte"].astype(np.int32))

            if load_vectors:
                vpath = checked_path(_resolve_segment_path(atlas_path, seg["vectors_path"]), must_exist=True)
                if verify_hashes and verify_vectors and file_sha256(vpath) != seg["vectors_sha256"]:
                    raise IntegrityError(f"Tampered vectors file: {vpath}")
                vec_paths.append(vpath)
                if seg.get("late_vectors_path"):
                    lpath = checked_path(_resolve_segment_path(atlas_path, seg["late_vectors_path"]), must_exist=True)
                    if verify_hashes and verify_vectors and file_sha256(lpath) != seg["late_vectors_sha256"]:
                        raise IntegrityError(f"Tampered late vectors file: {lpath}")
                    late_paths.append(lpath)
                else:
                    all_have_late = False
            else:
                all_have_late = False

            if verify_source_blobs:
                bpath = checked_path(_resolve_segment_path(atlas_path, seg["docs_bin_path"]), must_exist=True)
                if file_sha256(bpath) != seg["docs_bin_sha256"]:
                    raise IntegrityError(f"Tampered source docs.bin: {bpath}")

        bank_isolated = SegmentedVectorBank.from_paths(vec_paths, dim=dim) if load_vectors else None
        bank_late = (
            SegmentedVectorBank.from_paths(late_paths, dim=dim) if (load_vectors and all_have_late and late_paths) else None
        )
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
        """Build and persist a versioned latent Atlas on disk with immutable staging."""
        check_ram_guard(declared_additional_gb=4.0, admission=True)
        t0 = monotonic()
        if mode not in {"isolated", "late", "both"}:
            raise ValueError(f"Unsupported mode {mode!r}; expected 'isolated', 'late', or 'both'")
        if k_fine is not None and (int(k_fine) < 1 or int(k_fine) > MAX_K_FINE):
            raise ValueError(f"k_fine must be in [1, {MAX_K_FINE}], got {k_fine}")
        if k_coarse is not None and int(k_coarse) < 1:
            raise ValueError(f"k_coarse must be >= 1, got {k_coarse}")

        out_path = checked_path(Path(out_dir), must_exist=False)
        db_file = out_path / "atlas.sqlite3"
        has_live_head = False
        if db_file.is_file():
            try:
                with closing(_connect_db(db_file, write=False)) as conn:
                    hrow = conn.execute("SELECT pin FROM head WHERE singleton = 1").fetchone()
                    has_live_head = bool(hrow is not None and hrow[0] is not None)
            except Exception:
                has_live_head = False
        if has_live_head and not overwrite:
            raise FileExistsError(f"Atlas already exists at {out_path}; pass overwrite=True or use load()")
        if overwrite and out_path.exists():
            if not has_live_head:
                raise ValueError(f"Refusing overwrite on non-atlas directory: {out_path}")
            # Stage replacement completely inside a sibling directory before touching the live atlas!
            staging_root = out_path.parent / f".staging_{out_path.name}_{secrets.token_hex(4)}"
            backup_root = out_path.parent / f".backup_{out_path.name}_{secrets.token_hex(4)}"
            swapped = False
            try:
                built = cls._build_into_directory(
                    source=source,
                    out_path=staging_root,
                    encoder=encoder,
                    mode=mode,
                    include_late=include_late,
                    k_fine=k_fine,
                    k_coarse=k_coarse,
                    corpus_id=corpus_id,
                    rfc_pin=rfc_pin,
                    device=device,
                    custom_encoder=custom_encoder,
                    custom_dim=custom_dim,
                    verify_source_hashes=verify_source_hashes,
                    started=t0,
                )
                enc_keep = built._encoder
                built.close()
                out_path.replace(backup_root)
                try:
                    staging_root.replace(out_path)
                    swapped = True
                    reloaded = cls.load(
                        out_path,
                        verify_hashes=True,
                        verify_vectors=False,
                        encoder=enc_keep,
                        device=device,
                    )
                except Exception:
                    if swapped and out_path.exists():
                        failed_swap = out_path.parent / f".failed_{out_path.name}_{secrets.token_hex(4)}"
                        try:
                            out_path.replace(failed_swap)
                        finally:
                            shutil.rmtree(failed_swap, ignore_errors=True)
                    if backup_root.exists() and not out_path.exists():
                        backup_root.replace(out_path)
                    raise
                shutil.rmtree(backup_root, ignore_errors=True)
                return reloaded
            except Exception:
                shutil.rmtree(staging_root, ignore_errors=True)
                raise

        return cls._build_into_directory(
            source=source,
            out_path=out_path,
            encoder=encoder,
            mode=mode,
            include_late=include_late,
            k_fine=k_fine,
            k_coarse=k_coarse,
            corpus_id=corpus_id,
            rfc_pin=rfc_pin,
            device=device,
            custom_encoder=custom_encoder,
            custom_dim=custom_dim,
            verify_source_hashes=verify_source_hashes,
            started=t0,
        )

    @classmethod
    def _build_into_directory(
        cls,
        *,
        source: str | Path | Any,
        out_path: Path,
        encoder: str,
        mode: str,
        include_late: bool,
        k_fine: int | None,
        k_coarse: int | None,
        corpus_id: str | None,
        rfc_pin: str | None,
        device: str,
        custom_encoder: BaseEncoder | Callable | None,
        custom_dim: int | None,
        verify_source_hashes: bool,
        started: float,
    ) -> "Atlas":
        out_path.mkdir(parents=True, exist_ok=True)
        _init_db(out_path / "atlas.sqlite3")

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
                started=started,
            )

        if hasattr(source, "documents") and isinstance(source.documents, dict) and hasattr(source, "id"):
            cid = corpus_id or str(source.id).replace("/", "_")
            corpus_kind = _detect_corpus_kind(cid)
            raw_docs = _normalize_doc_inputs(source.documents.values())
            source_origin = f"loader:{source.id}"
        elif isinstance(source, (str, Path)):
            cid_auto, corpus_kind, raw_docs = _load_source_directory(Path(source), rfc_pin=rfc_pin)
            cid = corpus_id or cid_auto
            source_origin = str(Path(source).resolve())
        elif isinstance(source, Iterable):
            cid = corpus_id or "custom_corpus"
            corpus_kind = _detect_corpus_kind(cid)
            raw_docs = _normalize_doc_inputs(source)
            source_origin = "in_memory_documents"
        else:
            raise TypeError(f"Unsupported atlas build source: {type(source).__name__}")

        if not raw_docs:
            raise ValueError("No admissible documents supplied to build()")

        seen_ids: set[str] = set()
        for row in raw_docs:
            if row["doc_id"] in seen_ids:
                raise ValueError(f"Duplicate doc_id in build input: {row['doc_id']}")
            seen_ids.add(row["doc_id"])

        enc_name = "bge_isolated" if encoder == "auto" else encoder
        if mode in {"late", "both"} and enc_name == "bge_isolated":
            enc_name = "nomic_isolated"
        enc_obj = make_encoder(enc_name, device=device, custom_encoder=custom_encoder, dim=custom_dim)
        want_late = bool(include_late or mode in {"late", "both"})
        obsoleted_rfcs = (
            detect_obsoleted_rfcs_map([(r["doc_id"], r["text"]) for r in raw_docs]) if corpus_kind == "rfc" else {}
        )

        # Unique immutable staging directory so concurrent initial builders NEVER overwrite each other's base files!
        base_name = f"base_{secrets.token_hex(4)}"
        base_dir = out_path / base_name
        bank_iso: SegmentedVectorBank | None = None
        bank_late: SegmentedVectorBank | None = None
        committed = False
        try:
            seg_meta, envelopes, u_doc_idx, u_sb, u_eb = _stage_and_encode_segment(
                base_dir,
                raw_docs,
                corpus_kind=corpus_kind,
                encoder=enc_obj,
                encode_late=want_late,
                start_doc_idx=0,
                start_unit_idx=0,
                source_bank_name=base_name,
                obsoleted_rfcs=obsoleted_rfcs,
            )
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
                SegmentedVectorBank.from_paths(
                    [_resolve_segment_path(out_path, seg_meta["late_vectors_path"])], dim=enc_obj.dim
                )
                if seg_meta.get("late_vectors_path")
                else None
            )
            if mode in {"late", "both"} and bank_late is None:
                raise ValueError(f"mode={mode!r} requires a contextual late bank, which was not produced")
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
            atlas_obj, committed = cls._finalize_commit(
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
                build_wall_s=round(monotonic() - started, 3),
            )
            return atlas_obj
        except Exception:
            if not committed:
                if bank_iso is not None:
                    bank_iso.close()
                if bank_late is not None:
                    bank_late.close()
                shutil.rmtree(base_dir, ignore_errors=True)
            raise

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
        # Classify precomputed corpus strictly from pinned corpus name (never unpinned source_root metadata!).
        corpus_kind = _detect_corpus_kind(name)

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
            if bank_ready("nomic_isolated") is not None:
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
            if mode in {"late", "both"} and late_meta is None:
                raise FileNotFoundError(f"Requested mode={mode!r} but {name}/nomic_late is incomplete")
        elif mode in {"late", "both"}:
            raise ValueError(f"mode={mode!r} requires nomic_isolated + nomic_late (got {iso_key})")

        # Independently verify against checked-in precompute/MANIFEST.json (fail closed when verify_source_hashes=True!).
        if verify_source_hashes:
            if not PRECOMPUTE_MANIFEST.is_file():
                raise IntegrityError(f"Missing checked-in precompute manifest required for hash pinning: {PRECOMPUTE_MANIFEST}")
            pman = read_json(PRECOMPUTE_MANIFEST)
            c_entry = pman.get("corpora", {}).get(name)
            if not c_entry:
                raise IntegrityError(f"{name}: missing corpus entry in checked-in precompute/MANIFEST.json")
            for key in ("docs_bin_sha256", "docs_jsonl_sha256", "roster_sha256", "unit_index_sha256"):
                if not c_entry.get(key) or c_entry.get(key) != meta.get(key):
                    raise IntegrityError(f"{name}: staged {key} disagrees with checked-in precompute/MANIFEST.json")
            bank_entries = {
                (b["corpus"], b["encoder"]): b
                for b in pman.get("banks", [])
                if b.get("status") == "complete"
            }
            if (name, iso_key) not in bank_entries:
                raise IntegrityError(f"{name}/{iso_key}: missing complete bank entry in checked-in precompute/MANIFEST.json")
            if bank_entries[(name, iso_key)].get("array_sha256") != iso_meta.get("array_sha256"):
                raise IntegrityError(
                    f"{name}/{iso_key}: array_sha256 disagrees with checked-in precompute/MANIFEST.json"
                )
            if late_meta is not None:
                if (name, "nomic_late") not in bank_entries:
                    raise IntegrityError(f"{name}/nomic_late: missing complete bank entry in checked-in precompute/MANIFEST.json")
                if bank_entries[(name, "nomic_late")].get("array_sha256") != late_meta.get("array_sha256"):
                    raise IntegrityError(
                        f"{name}/nomic_late: array_sha256 disagrees with checked-in precompute/MANIFEST.json"
                    )

        docs_bin_path = checked_path(precomputed_dir / "docs.bin", precomputed_dir, must_exist=True)
        docs_jsonl_path = checked_path(precomputed_dir / "docs.jsonl", precomputed_dir, must_exist=True)
        roster_path = checked_path(precomputed_dir / "roster.jsonl", precomputed_dir, must_exist=True)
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
            if file_sha256(roster_path) != meta["roster_sha256"]:
                raise IntegrityError(f"{name}: roster.jsonl SHA-256 mismatch")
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
        if corpus_kind == "icici":
            # Fail closed if the authoritative ICICI split catalog is unavailable!
            if not (ICICI_ROOT / "manifest.jsonl").is_file():
                raise FileNotFoundError(
                    f"ICICI catalog manifest.jsonl is required for split custody: {ICICI_ROOT / 'manifest.jsonl'}"
                )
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

            is_admissible = allowed_path(Path(did)) and allowed_path(Path(src)) and allowed_title(title)
            if icici_admissible is not None:
                is_admissible = is_admissible and (did in icici_admissible)
            if not is_admissible:
                doc_active[i] = False
                doc_excluded[i] = True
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

            env = build_envelope_for_doc(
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
            _validate_doc_admission(
                doc_id=did,
                title=env.title,
                source=src,
                text=None,
                extra_fields=(
                    title,
                    env.ref_no,
                    env.doc_type,
                    env.date,
                    env.status,
                    env.issuer,
                    ",".join(env.superseded_by),
                ),
            )
            envelopes.append(env)

        dim = int(ENCODER_SPECS[iso_key]["dim"])
        bank_iso: SegmentedVectorBank | None = None
        bank_late: SegmentedVectorBank | None = None
        committed = False
        try:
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

            atlas_obj, committed = cls._finalize_commit(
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
            return atlas_obj
        except Exception:
            if not committed:
                if bank_iso is not None:
                    bank_iso.close()
                if bank_late is not None:
                    bank_late.close()
            raise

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
    ) -> tuple["Atlas", bool]:
        snap_id = (
            f"g{generation:04d}_"
            f"{json_sha256({'gen': generation, 'ev': event, 'n': len(envelopes), 'u': int(hierarchy.fine_counts.sum())})[:10]}_"
            f"{secrets.token_hex(3)}"
        )
        snap_dir = out_path / "snapshots" / snap_id
        snap_dir.mkdir(parents=True, exist_ok=True)
        lat_path = snap_dir / "latent.npz"
        env_path = snap_dir / "envelopes.json"
        committed = False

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
            committed = True
        except Exception:
            if not committed:
                shutil.rmtree(snap_dir, ignore_errors=True)
            raise

        atlas_obj = cls(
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
        return atlas_obj, committed

    def _active_bank(self, bank_choice: str) -> tuple[SegmentedVectorBank, str]:
        if self.bank_isolated is None:
            raise RuntimeError("Atlas was loaded with load_vectors=False; reload with vectors to run map()")
        choice = self.default_bank if bank_choice == "default" else bank_choice
        if choice == "isolated":
            return self.bank_isolated, "isolated"
        if choice == "late":
            if self.bank_late is None:
                raise ValueError(f"Atlas {self.corpus_id} does not contain a late vector bank")
            return self.bank_late, "late"
        if choice == "both":
            if self.bank_late is None:
                raise ValueError(f"Atlas {self.corpus_id} does not contain a late vector bank for bank='both'")
            return self.bank_isolated, "both"
        raise ValueError(f"Invalid bank={bank_choice!r}; expected 'default', 'isolated', 'late', or 'both'")

    def _format_pointer(self, doc_id: str, start_byte: int, end_byte: int) -> str:
        return f"{doc_id}@{start_byte}-{end_byte}"

    def _format_pointer_uri(self, doc_id: str, start_byte: int, end_byte: int) -> str:
        return f"atlas://{self.corpus_id}@{self.pin}/{doc_id}#{start_byte}-{end_byte}"

    def _parse_pointer(
        self, pointer: str | dict[str, Any]
    ) -> tuple[str | None, str | None, str, int | None, int | None, str | None]:
        """Parse pointer -> (corpus_id_opt, pin_opt, doc_id, start_byte, end_byte, expected_span_sha)."""
        if isinstance(pointer, dict):
            raw_uri = pointer.get("pointer_uri")
            raw_short = pointer.get("pointer")
            parsed_uri = self._parse_pointer(str(raw_uri)) if raw_uri else None
            parsed_short = self._parse_pointer(str(raw_short)) if raw_short else None
            if parsed_uri is not None and parsed_short is not None:
                if (
                    parsed_uri[2] != parsed_short[2]
                    or parsed_uri[3] != parsed_short[3]
                    or parsed_uri[4] != parsed_short[4]
                    or (parsed_uri[0] and parsed_short[0] and parsed_uri[0] != parsed_short[0])
                    or (parsed_uri[1] and parsed_short[1] and parsed_uri[1].lower() != parsed_short[1].lower())
                ):
                    raise ValueError(
                        f"Conflicting pointer_uri and pointer in dict: {raw_uri!r} vs {raw_short!r}"
                    )
            base = parsed_uri or parsed_short
            raw_sb = pointer.get("start_byte")
            raw_eb = pointer.get("end_byte")
            if raw_sb is not None and type(raw_sb) is not int:
                raise ValueError(f"start_byte must be an exact int, got {raw_sb!r} ({type(raw_sb).__name__})")
            if raw_eb is not None and type(raw_eb) is not int:
                raise ValueError(f"end_byte must be an exact int, got {raw_eb!r} ({type(raw_eb).__name__})")
            d_sb = raw_sb
            d_eb = raw_eb
            if (d_sb is None) != (d_eb is None):
                raise ValueError("Pointer dict must supply both 'start_byte' and 'end_byte', or neither")

            if base is not None:
                p_cid, p_pin, doc_id, sb, eb, _ = base
                if pointer.get("doc_id") is not None and str(pointer["doc_id"]) != doc_id:
                    raise ValueError(f"Conflicting doc_id in pointer dict: {doc_id!r} vs {pointer['doc_id']!r}")
                if d_sb is not None and ((sb is not None and sb != d_sb) or (eb is not None and eb != d_eb)):
                    raise ValueError(
                        f"Conflicting byte spans in pointer dict: ({sb}, {eb}) vs ({d_sb}, {d_eb})"
                    )
                sb = sb if sb is not None else d_sb
                eb = eb if eb is not None else d_eb
                d_pin = pointer.get("pin")
                if p_pin and d_pin and p_pin.lower() != str(d_pin).lower():
                    raise ValueError(f"Conflicting pins in pointer dict: {p_pin!r} vs {d_pin!r}")
                d_cid = pointer.get("corpus_id")
                if p_cid and d_cid and p_cid != d_cid:
                    raise ValueError(f"Conflicting corpus_id in pointer dict: {p_cid!r} vs {d_cid!r}")
                return (
                    p_cid or d_cid,
                    p_pin or (str(d_pin) if d_pin else None),
                    doc_id,
                    sb,
                    eb,
                    pointer.get("span_sha256"),
                )
            if not pointer.get("doc_id"):
                raise ValueError(f"Pointer dict missing 'doc_id'/'pointer'/'pointer_uri': {pointer!r}")
            return (
                pointer.get("corpus_id"),
                str(pointer["pin"]) if pointer.get("pin") else None,
                str(pointer["doc_id"]),
                d_sb,
                d_eb,
                pointer.get("span_sha256"),
            )
        raw = str(pointer).strip()
        m = _POINTER_URI_RE.fullmatch(raw)
        if m:
            cid_str, pin_str, doc_id, sb, eb = m.groups()
            return cid_str, pin_str, doc_id, (int(sb) if sb is not None else None), (int(eb) if eb is not None else None), None
        m = _POINTER_SHORT_RE.fullmatch(raw)
        if m:
            doc_id, sb, eb = m.groups()
            return None, None, doc_id, int(sb), int(eb), None
        if raw:
            return None, None, raw, None, None, None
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
        self._require_open()
        if context_bytes < 0:
            raise ValueError(f"context_bytes must be >= 0, got {context_bytes}")
        if max_bytes is not None and max_bytes <= 0:
            raise ValueError(f"max_bytes must be > 0, got {max_bytes}")

        ptr_cid, ptr_pin, doc_id, start_byte, end_byte, expected_span_sha = self._parse_pointer(pointer)
        if ptr_cid is not None and ptr_cid != self.corpus_id:
            raise ValueError(f"Pointer corpus_id {ptr_cid!r} does not match atlas corpus_id {self.corpus_id!r}")
        if ptr_pin is not None and pin is not None:
            p1, p2 = ptr_pin.lower(), pin.lower()
            if p1 != p2 and not (len(p1) >= 8 and len(p2) >= 8 and (p1.startswith(p2) or p2.startswith(p1))):
                raise ValueError(f"Conflicting pins: pointer carries {ptr_pin!r}, caller passed pin={pin!r}")

        target_pin = pin or ptr_pin
        if target_pin is not None:
            if not _HEX_PIN_RE.fullmatch(target_pin):
                raise ValueError(f"Invalid pin prefix (expected 8..64 hex chars): {target_pin!r}")
            t_low = target_pin.lower()
            if not self.pin.startswith(t_low):
                hist = Atlas.load(
                    self.atlas_dir,
                    pin=t_low,
                    verify_hashes=True,
                    verify_vectors=False,
                    load_vectors=False,
                    device=self.device,
                )
                try:
                    fwd = {
                        "doc_id": doc_id,
                        "start_byte": start_byte,
                        "end_byte": end_byte,
                        "span_sha256": expected_span_sha,
                    }
                    return hist.open(fwd, context_bytes=context_bytes, max_bytes=max_bytes)
                finally:
                    hist.close()

        env = self.env_by_doc_id.get(doc_id)
        if env is None or not self.hierarchy.doc_active[env.doc_idx] or self.hierarchy.doc_excluded[env.doc_idx]:
            if doc_id in self.withdrawal_ledger:
                raise UnavailablePointerError(
                    f"Document {doc_id!r} was withdrawn at generation {self.withdrawal_ledger[doc_id]['withdrawn_at_gen']} "
                    f"and cannot be opened at pin {self.pin[:12]}"
                )
            raise UnavailablePointerError(f"Pointer document {doc_id!r} is unavailable at pin {self.pin[:12]}")

        if max_bytes is not None and start_byte is None and end_byte is None and env.bytes > max_bytes:
            raise ValueError(f"Document {doc_id!r} ({env.bytes} bytes) exceeds max_bytes={max_bytes}")

        blob = self._get_blob(env.source_bank)
        doc_bytes = bytes(blob[env.blob_start : env.blob_end])
        if len(doc_bytes) != env.bytes or bytes_sha256(doc_bytes) != env.sha256:
            raise IntegrityError(f"Pinned source SHA-256 verification failed for {doc_id!r}")

        # Check full verified document for secrets so split-boundary key material can never leak.
        full_doc_text = doc_bytes.decode("utf-8")
        check_text_safe(full_doc_text, label=f"open:{doc_id}")

        if start_byte is None or end_byte is None:
            sb, eb = 0, len(doc_bytes)
            orig_span_sha = bytes_sha256(doc_bytes)
        else:
            sb, eb = int(start_byte), int(end_byte)
            if sb < 0 or eb < sb or eb > len(doc_bytes):
                raise ValueError(f"Byte span [{sb}, {eb}) out of bounds for {doc_id!r} ({len(doc_bytes)} bytes)")
            orig_span_sha = bytes_sha256(doc_bytes[sb:eb])
            if expected_span_sha is not None and orig_span_sha != expected_span_sha:
                raise IntegrityError(f"Pinned span SHA-256 mismatch for {doc_id}@{sb}-{eb}")
            if context_bytes > 0:
                lo_u, hi_u = env.unit_start, env.unit_end
                starts = self.unit_start_byte[lo_u:hi_u]
                ends = self.unit_end_byte[lo_u:hi_u]
                if len(starts):
                    half = max(0, int(context_bytes) - (eb - sb)) // 2
                    left_i = int(np.searchsorted(starts, max(0, sb - half), side="right")) - 1
                    left_i = max(0, min(left_i, len(starts) - 1))
                    right_i = int(np.searchsorted(ends, min(len(doc_bytes), eb + half), side="left"))
                    right_i = max(left_i, min(right_i, len(ends) - 1))
                    sb = min(sb, int(starts[left_i]))
                    eb = max(eb, int(ends[right_i]))

        span_bytes = doc_bytes[sb:eb]
        if max_bytes is not None and len(span_bytes) > max_bytes:
            raise ValueError(f"Requested span {doc_id}@{sb}-{eb} ({len(span_bytes)} bytes) exceeds max_bytes={max_bytes}")
        span_sha = bytes_sha256(span_bytes)
        if expected_span_sha is not None and start_byte is None and span_sha != expected_span_sha:
            raise IntegrityError(f"Pinned span SHA-256 mismatch for {doc_id}")
        try:
            text = span_bytes.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise IntegrityError(f"Invalid UTF-8 slice for {doc_id}@{sb}-{eb}") from exc

        return OpenedSpan(
            pointer=self._format_pointer(env.doc_id, sb, eb),
            pointer_uri=self._format_pointer_uri(env.doc_id, sb, eb),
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

    def _coarse_organization(self, cid: int) -> dict[str, Any]:
        """Compute cached corpus-organization summary (issuers, families, dates, statuses) for super-region Cxx."""
        cached = self._coarse_org_cache.get(cid)
        if cached is not None:
            return cached
        doc_ids = self._coarse_primary_docs[cid] if 0 <= cid < len(self._coarse_primary_docs) else []
        docs = [self.envelopes[d] for d in doc_ids]
        issuers = dict(Counter(e.issuer for e in docs if e.issuer).most_common(4))
        types = dict(Counter(e.doc_type for e in docs).most_common(4))
        statuses = dict(Counter(e.status or "unspecified" for e in docs).most_common(4))
        dates = sorted({e.date for e in docs if e.date})
        org = {
            "coarse_id": f"C{cid:02d}",
            "issuers": issuers,
            "types": types,
            "date_range": {
                "min": dates[0] if dates else "",
                "max": dates[-1] if dates else "",
                "count_dated": sum(1 for e in docs if e.date),
            },
            "statuses": statuses,
            "doc_count": len(docs),
            "unit_count": int(self.hierarchy.coarse_counts[cid]) if 0 <= cid < len(self.hierarchy.coarse_counts) else 0,
        }
        self._coarse_org_cache[cid] = org
        return org

    def _resolve_authority_witnesses(self, doc_indices: Iterable[int]) -> list[dict[str, Any]]:
        """Resolve stored superseded_by custody pointers (e.g. RFC supersession header or ICICI successor)."""
        witnesses: list[dict[str, Any]] = []
        seen_w: set[str] = set()
        for d in doc_indices:
            env = self.envelopes[d]
            if not env.superseded_by:
                continue
            for w_id in env.superseded_by:
                if w_id in seen_w:
                    continue
                w_env = self.env_by_doc_id.get(w_id)
                if w_env is not None and self.hierarchy.doc_active[w_env.doc_idx]:
                    seen_w.add(w_id)
                    if w_env.bytes <= 2048:
                        sb, eb = 0, w_env.bytes
                    elif w_env.unit_end > w_env.unit_start:
                        sb = int(self.unit_start_byte[w_env.unit_start])
                        eb = int(self.unit_end_byte[w_env.unit_start])
                        for u_i in range(w_env.unit_start, w_env.unit_end):
                            cand_e = int(self.unit_end_byte[u_i])
                            if cand_e <= 2048:
                                eb = cand_e
                            else:
                                break
                    else:
                        sb, eb = 0, w_env.bytes
                    witnesses.append(
                        {
                            "doc_id": w_env.doc_id,
                            "title": w_env.title,
                            "doc_type": w_env.doc_type,
                            "date": w_env.date,
                            "status": w_env.status,
                            "role": f"supersession_witness_for:{env.doc_id}",
                            "pointer": self._format_pointer(w_env.doc_id, sb, eb),
                            "pointer_uri": self._format_pointer_uri(w_env.doc_id, sb, eb),
                        }
                    )
                    if len(witnesses) >= 4:
                        return witnesses
        return witnesses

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
        self._require_open()
        if scan_mode not in {"auto", "exact", "hierarchical"}:
            raise ValueError(f"Invalid scan_mode={scan_mode!r}; expected 'auto', 'exact', or 'hierarchical'")
        if k_regions < 1:
            raise ValueError(f"k_regions must be >= 1, got {k_regions}")
        if max_representatives < 1:
            raise ValueError(f"max_representatives must be >= 1, got {max_representatives}")
        if candidate_regions is not None and candidate_regions < 1:
            raise ValueError(f"candidate_regions must be >= 1, got {candidate_regions}")

        if pin is not None:
            if not _HEX_PIN_RE.fullmatch(pin):
                raise ValueError(f"Invalid pin prefix (expected 8..64 hex chars): {pin!r}")
            if not self.pin.startswith(pin.lower()):
                hist = Atlas.load(
                    self.atlas_dir,
                    pin=pin.lower(),
                    verify_hashes=True,
                    encoder=self._encoder,
                    device=self.device,
                )
                try:
                    return hist.map(
                        query,
                        k_regions=k_regions,
                        bank=bank,
                        scan_mode=scan_mode,
                        summarizer=summarizer,
                        max_representatives=max_representatives,
                        candidate_regions=candidate_regions,
                    )
                finally:
                    hist.close()

        t_start = monotonic()
        query_clean = clean_whitespace(query, 600)
        if not query_clean:
            raise ValueError("Query must be non-empty")

        vec_bank, active_bank_label = self._active_bank(bank)

        t_enc0 = monotonic()
        aspects = _extract_query_aspects(query_clean)
        q_batch = l2_normalize_np(self.encoder.encode_queries([query_clean, *aspects]))
        q_vec = q_batch[0]
        aspect_vecs = q_batch[1:] if len(aspects) else np.zeros((0, self.dim), dtype=np.float32)
        encode_ms = (monotonic() - t_enc0) * 1000.0

        return self._map_from_encoded(
            query_clean=query_clean,
            q_vec=q_vec,
            aspects=aspects,
            aspect_vecs=aspect_vecs,
            vec_bank=vec_bank,
            active_bank_label=active_bank_label,
            k_regions=k_regions,
            scan_mode=scan_mode,
            summarizer=summarizer,
            max_representatives=max_representatives,
            candidate_regions=candidate_regions,
            encode_ms=encode_ms,
            t_start=t_start,
        )

    def _map_from_encoded(
        self,
        *,
        query_clean: str,
        q_vec: np.ndarray,
        aspects: list[str],
        aspect_vecs: np.ndarray,
        vec_bank: SegmentedVectorBank,
        active_bank_label: str,
        k_regions: int,
        scan_mode: str,
        summarizer: str | Callable[[dict[str, Any]], dict[str, Any] | str],
        max_representatives: int,
        candidate_regions: int | None,
        encode_ms: float,
        t_start: float,
        doc_vecs_f32: np.ndarray | None = None,
    ) -> OrientationMap:
        h = self.hierarchy
        active_unit_total = int(h.fine_counts.sum())
        active_doc_total = int(h.doc_active.sum())
        if active_unit_total == 0:
            empty_abs = AbsenceReport(
                coverage_tier="sparse_or_absent",
                gap_confidence="low",
                confidence_score=0.0,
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
                bank=active_bank_label,
                scan_mode="exact",
                text=f"ATLAS ORIENTATION MAP | corpus={self.corpus_id} | empty corpus",
                summary="Atlas has zero active documents.",
                regions=[],
                absence=empty_abs,
                stats={"units_scored": 0, "units_total": 0, "docs_scored": 0, "docs_total": 0, "latency_ms": 0.0},
            )

        # 2. Multi-scale latent scoring: coarse regions, fine regions, ALL active docs, and units.
        t_scan0 = monotonic()
        s_coarse = h.coarse_centroids @ q_vec
        s_fine = np.where(h.fine_counts > 0, h.fine_centroids @ q_vec, -2.0)

        if doc_vecs_f32 is None:
            doc_vecs_f32 = h.doc_vecs.astype(np.float32)
        s_doc_raw = doc_vecs_f32 @ q_vec
        s_doc_live = np.where(h.doc_active, s_doc_raw, -2.0)

        use_exact = scan_mode == "exact" or (scan_mode == "auto" and active_unit_total <= 300_000)
        effective_scan = "exact" if use_exact else "hierarchical"

        fully_scanned_regions: set[int] = set()
        if use_exact:
            unit_ids = np.flatnonzero(h.unit_fine_id >= 0).astype(np.int32)
            fully_scanned_regions = {int(r) for r in np.flatnonzero(h.fine_counts > 0)}
            if active_bank_label == "both" and self.bank_late is not None and self.bank_isolated is not None:
                s_iso_all = self.bank_isolated.dot_all(q_vec)[unit_ids]
                s_late_all = self.bank_late.dot_all(q_vec)[unit_ids]
                ord_iso = np.argsort(-s_iso_all, kind="stable")
                ord_late = np.argsort(-s_late_all, kind="stable")
                r_iso = np.empty(len(unit_ids), dtype=np.int32)
                r_late = np.empty(len(unit_ids), dtype=np.int32)
                r_iso[ord_iso] = np.arange(len(unit_ids), dtype=np.int32)
                r_late[ord_late] = np.arange(len(unit_ids), dtype=np.int32)
                unit_rank_scores = (1.0 / (61.0 + r_iso) + 1.0 / (61.0 + r_late)).astype(np.float32)
                unit_cos = np.maximum(s_iso_all, s_late_all).astype(np.float32)
            else:
                unit_cos = vec_bank.dot_all(q_vec)[unit_ids].astype(np.float32)
                unit_rank_scores = unit_cos
        else:
            n_cand_r = candidate_regions or min(h.k_fine, max(20, k_regions * 4))
            top_r_ids = np.argsort(-s_fine, kind="stable")[:n_cand_r]
            fully_scanned_regions = {int(r) for r in top_r_ids if h.fine_counts[int(r)] > 0}
            parts: list[np.ndarray] = [h.region_units(int(r)) for r in top_r_ids if h.fine_counts[int(r)] > 0]
            top_d_n = min(active_doc_total, 128)
            top_d_raw = (
                np.argpartition(-s_doc_live, top_d_n - 1)[:top_d_n]
                if active_doc_total > top_d_n
                else np.flatnonzero(h.doc_active)
            )
            # Zero-metadata local within-region contrastive residual cosine: cos(z_d - mu_r, q - mu_r).
            # Whitens regional boilerplate anisotropy using ONLY existing fine centroids and doc_vecs!
            r_of_d = h.doc_primary_region
            valid_d_mask = h.doc_active & (r_of_d >= 0) & (r_of_d < h.k_fine)
            s_doc_contrast = np.full(len(h.doc_active), -2.0, dtype=np.float32)
            if valid_d_mask.any():
                v_idx = np.flatnonzero(valid_d_mask)
                mu_d = h.fine_centroids[r_of_d[v_idx]]
                z_d = doc_vecs_f32[v_idx]
                z_dot_mu = np.sum(z_d * mu_d, axis=1)
                q_dot_mu = s_fine[r_of_d[v_idx]]
                num = s_doc_raw[v_idx] - z_dot_mu - q_dot_mu + 1.0
                z_res_norm = np.sqrt(np.maximum(1e-8, 2.0 - 2.0 * z_dot_mu))
                q_res_norm = np.sqrt(np.maximum(1e-8, 2.0 - 2.0 * q_dot_mu))
                c_cos = np.clip(num / (z_res_norm * q_res_norm), -1.0, 1.0)
                s_doc_contrast[v_idx] = 0.65 * s_doc_raw[v_idx] + 0.35 * np.maximum(0.0, c_cos)
            top_d_con = (
                np.argpartition(-s_doc_contrast, top_d_n - 1)[:top_d_n]
                if active_doc_total > top_d_n
                else np.flatnonzero(h.doc_active)
            )
            top_d_ids = np.unique(np.concatenate([top_d_raw, top_d_con]))
            for d in top_d_ids:
                if h.doc_active[int(d)]:
                    env = self.envelopes[int(d)]
                    if env.unit_end > env.unit_start:
                        parts.append(np.arange(env.unit_start, env.unit_end, dtype=np.int32))
            unit_ids = np.unique(np.concatenate(parts)) if parts else np.zeros(0, dtype=np.int32)
            unit_ids = unit_ids[h.unit_fine_id[unit_ids] >= 0]
            if active_bank_label == "both" and self.bank_late is not None and self.bank_isolated is not None:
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
        best_unit_cos = float(unit_cos.max()) if units_scored > 0 else 0.0

        # Compute exact per-region witness statistics from ALL units in every candidate region (zero top-K truncation!).
        scored_rids = h.unit_fine_id[unit_ids].astype(np.int32)
        bg_mean = float(h.calibration.get("bg_mean", 0.35))
        bg_std = float(max(h.calibration.get("bg_std", 0.10), 1e-4))
        bg_p90 = float(h.calibration.get("bg_p90", 0.50))
        bg_p95 = float(h.calibration.get("bg_p95", 0.55))
        nn_p05 = float(h.calibration.get("nn_p05", 0.45))
        nn_p25 = float(h.calibration.get("nn_p25", 0.60))

        # Top global neighborhood (for matched_units / matched_docs reporting).
        top_n = min(units_scored, max(128, k_regions * 64))
        if units_scored > top_n:
            top_local = np.argpartition(-unit_rank_scores, top_n - 1)[:top_n]
            top_local = top_local[np.argsort(-unit_rank_scores[top_local], kind="stable")]
        else:
            top_local = np.argsort(-unit_rank_scores, kind="stable")

        top_units = unit_ids[top_local]
        top_cos = unit_cos[top_local]
        region_nh_hits: dict[int, list[tuple[float, int, int]]] = defaultdict(list)
        for cos_val, uid in zip(top_cos.tolist(), top_units.tolist(), strict=True):
            r = int(h.unit_fine_id[uid])
            if r >= 0:
                region_nh_hits[r].append((float(cos_val), int(uid), int(self.unit_doc_idx[uid])))

        # Exact max cosine per scored region via np.maximum.at (O(units_scored), zero truncation!).
        region_exact_max = np.full(h.k_fine, -2.0, dtype=np.float32)
        if units_scored > 0:
            np.maximum.at(region_exact_max, scored_rids, unit_cos)

        candidate_r_set = set(region_nh_hits.keys())
        for r in np.argsort(-region_exact_max, kind="stable")[: max(k_regions * 3, 12)]:
            if region_exact_max[int(r)] > -1.5:
                candidate_r_set.add(int(r))
        for r in np.argsort(-s_fine, kind="stable")[: max(k_regions * 2, 10)]:
            if h.fine_counts[int(r)] > 0:
                candidate_r_set.add(int(r))

        def _exact_region_doc_best(
            r_uid_arr: np.ndarray, r_cos_arr: np.ndarray, r_rank_arr: np.ndarray
        ) -> tuple[float, float, list[tuple[int, float, int]], list[tuple[float, int, int]]]:
            """Compute exact max, top-5 mean, and best unit per DISTINCT doc across ALL units in a region."""
            max_u = float(r_cos_arr.max())
            top5_n = min(5, len(r_cos_arr))
            top5_vals = (
                np.partition(r_cos_arr, len(r_cos_arr) - top5_n)[-top5_n:]
                if len(r_cos_arr) > top5_n
                else r_cos_arr
            )
            top5_m = float(np.mean(top5_vals))
            order = np.argsort(-r_rank_arr, kind="stable")
            ordered_uids = r_uid_arr[order]
            ordered_cos = r_cos_arr[order]
            ordered_dids = self.unit_doc_idx[ordered_uids]
            # Vectorized first-occurrence unique over distinct documents (zero unit-count cap!).
            _, first_idx = np.unique(ordered_dids, return_index=True)
            first_idx.sort()
            distinct_doc_best = [
                (int(ordered_dids[i]), float(ordered_cos[i]), int(ordered_uids[i]))
                for i in first_idx
            ]
            top_w_n = min(32, len(order))
            top_witnesses = [
                (float(ordered_cos[i]), int(ordered_uids[i]), int(ordered_dids[i]))
                for i in range(top_w_n)
            ]
            return max_u, top5_m, distinct_doc_best, top_witnesses

        scored_regions: list[tuple[float, int, dict[str, Any]]] = []
        for r in sorted(candidate_r_set):
            if h.fine_counts[r] <= 0:
                continue
            c_cos = float(s_fine[r])
            nh_hits = region_nh_hits.get(r, [])
            if r in fully_scanned_regions and region_exact_max[r] > -1.5:
                rmask = scored_rids == r
                max_u_cos, top5_mean, doc_best_list, region_witnesses = _exact_region_doc_best(
                    unit_ids[rmask], unit_cos[rmask], unit_rank_scores[rmask]
                )
            else:
                # Score this candidate region's complete unit CSR so hierarchical mode NEVER reports truncated partial stats!
                r_all_uids = h.region_units(r)
                if len(r_all_uids) > 0:
                    if active_bank_label == "both" and self.bank_late is not None and self.bank_isolated is not None:
                        s_i = self.bank_isolated.dot_rows(r_all_uids, q_vec)
                        s_l = self.bank_late.dot_rows(r_all_uids, q_vec)
                        o_i = np.argsort(-s_i, kind="stable")
                        o_l = np.argsort(-s_l, kind="stable")
                        ri_r = np.empty(len(r_all_uids), dtype=np.int32)
                        rl_r = np.empty(len(r_all_uids), dtype=np.int32)
                        ri_r[o_i] = np.arange(len(r_all_uids), dtype=np.int32)
                        rl_r[o_l] = np.arange(len(r_all_uids), dtype=np.int32)
                        r_rank_arr = (1.0 / (61.0 + ri_r) + 1.0 / (61.0 + rl_r)).astype(np.float32)
                        r_cos_arr = np.maximum(s_i, s_l).astype(np.float32)
                    else:
                        r_cos_arr = vec_bank.dot_rows(r_all_uids, q_vec)
                        r_rank_arr = r_cos_arr
                    max_u_cos, top5_mean, doc_best_list, region_witnesses = _exact_region_doc_best(
                        r_all_uids, r_cos_arr, r_rank_arr
                    )
                    if max_u_cos > best_unit_cos:
                        best_unit_cos = max_u_cos
                else:
                    max_u_cos = c_cos
                    top5_mean = c_cos
                    doc_best_list = []
                    region_witnesses = []

            combined = 0.50 * max_u_cos + 0.30 * top5_mean + 0.20 * c_cos
            scored_regions.append(
                (
                    combined,
                    r,
                    {
                        "max_unit_cos": max_u_cos,
                        "top5_mean_cos": top5_mean,
                        "centroid_cos": c_cos,
                        "nh_hits": nh_hits,
                        "doc_best": doc_best_list,
                        "witnesses": region_witnesses,
                    },
                )
            )
        scored_regions.sort(key=lambda item: (-item[0], item[1]))
        chosen = scored_regions[:k_regions]
        chosen_r_ids = {r for _, r, _ in chosen}

        # Build structured RegionRecord facts with 100% pure latent representative ordering!
        raw_regions: list[dict[str, Any]] = []
        for rank_idx, (r_score, r, r_info) in enumerate(chosen, 1):
            cid = int(h.fine_to_coarse[r])
            nh_hits = r_info["nh_hits"]

            # Exact pure latent document ranking across ALL units in this region (never capped at 64 units!).
            ordered_docs: list[tuple[int, tuple[float, int]]] = [
                (did, (sc, uid)) for did, sc, uid in r_info["doc_best"]
            ]
            matched_doc_ids = {did for did, _ in ordered_docs}
            selected_docs = ordered_docs[:max_representatives]

            # Status contrasts surfaced in a SEPARATE custody list (never reordering latent representatives!).
            status_contrasts: list[dict[str, Any]] = []
            for d, (sc, uid) in ordered_docs[max_representatives:]:
                env_c = self.envelopes[d]
                if env_c.status not in {"active", "recorded", "unspecified"}:
                    sb_c, eb_c = int(self.unit_start_byte[uid]), int(self.unit_end_byte[uid])
                    status_contrasts.append(
                        {
                            "doc_id": env_c.doc_id,
                            "title": env_c.title,
                            "status": env_c.status,
                            "date": env_c.date,
                            "unit_score": round(float(sc), 4),
                            "pointer": self._format_pointer(env_c.doc_id, sb_c, eb_c),
                            "pointer_uri": self._format_pointer_uri(env_c.doc_id, sb_c, eb_c),
                        }
                    )
                    if len(status_contrasts) >= 2:
                        break

            primary_doc_ids = self._region_primary_docs[r]
            if primary_doc_ids:
                region_doc_set = set(primary_doc_ids) | matched_doc_ids
            else:
                r_units = h.region_units(r)
                resident = np.unique(self.unit_doc_idx[r_units]).tolist() if len(r_units) else []
                region_doc_set = {int(d) for d in resident if h.doc_active[int(d)]} | matched_doc_ids

            nh_doc_set = {did for _, _, did in nh_hits}
            stat_doc_ids = nh_doc_set if nh_doc_set else (matched_doc_ids or region_doc_set)
            stat_docs = [self.envelopes[d] for d in stat_doc_ids]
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
                ptr_uri = self._format_pointer_uri(env.doc_id, sb, eb)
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
                        "pointer_uri": ptr_uri,
                        "pin": self.pin,
                    }
                )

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

            coarse_org = self._coarse_organization(cid)
            coarse_docs_count = int(coarse_org["doc_count"])
            coarse_iss = ", ".join(f"{k}({v})" for k, v in list(coarse_org["issuers"].items())[:2])
            coarse_fam = ", ".join(f"{k}({v})" for k, v in list(coarse_org["types"].items())[:2])
            coarse_label = (
                f"Super-region C{cid:02d} ({coarse_fam or 'mixed'}"
                + (f"; issuers: {coarse_iss}" if coarse_iss else "")
                + f", {coarse_docs_count} docs, cos={float(s_coarse[cid]):.3f})"
            )
            auth_witnesses = self._resolve_authority_witnesses([d for d, _ in selected_docs] + list(stat_doc_ids)[:16])
            z_vs_bg = (r_info["max_unit_cos"] - bg_mean) / bg_std
            raw_regions.append(
                {
                    "region_id": f"R{r:03d}",
                    "parent_region_id": f"C{cid:02d}",
                    "rank": rank_idx,
                    "score": round(float(r_score), 4),
                    "label": "",
                    "coarse_label": coarse_label,
                    "coarse_organization": coarse_org,
                    "counts": {
                        "matched_units": len(nh_hits),
                        "matched_docs": len(nh_doc_set) if nh_doc_set else len(matched_doc_ids),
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
                    "authority_witnesses": auth_witnesses,
                    "status_contrasts": status_contrasts,
                    "sibling_regions": siblings[:2],
                }
            )

        # 3. Hedged Latent Absence & Top-Region Gap Signals (NEVER assert corpus-wide absence!).
        alignment_z = (best_unit_cos - bg_mean) / bg_std
        if best_unit_cos >= max(bg_p95, nn_p25) and alignment_z >= 2.0:
            coverage_tier = "strong"
        elif best_unit_cos >= max(bg_p90, nn_p05) and alignment_z >= 1.2:
            coverage_tier = "moderate"
        elif best_unit_cos >= (bg_mean + 0.5 * bg_std):
            coverage_tier = "weak"
        else:
            coverage_tier = "sparse_or_absent"

        # Calibrated gap confidence (0..1; capped strictly below 0.90 because latent top-region gaps are never proofs!).
        if effective_scan == "exact" and coverage_tier == "sparse_or_absent":
            confidence_score = min(0.85, max(0.55, round(0.75 - 0.10 * max(0.0, alignment_z), 2)))
            gap_confidence = "high"
        elif coverage_tier in {"weak", "sparse_or_absent"}:
            confidence_score = round(min(0.70, max(0.40, 0.65 - 0.08 * max(0.0, alignment_z))), 2)
            gap_confidence = "medium"
        else:
            confidence_score = 0.35
            gap_confidence = "low"

        absent_aspects: list[dict[str, Any]] = []
        outside_top_regions: list[dict[str, Any]] = []
        if len(aspects):
            top_region_units = np.asarray(
                [uid for _, _, r_info in chosen for _, uid, _ in r_info["witnesses"][:32]], dtype=np.int64
            )
            top_iso_vecs = (
                vec_bank.take_rows(top_region_units) if len(top_region_units) else np.zeros((0, self.dim), dtype=np.float32)
            )
            top_late_vecs = (
                self.bank_late.take_rows(top_region_units)
                if (active_bank_label == "both" and self.bank_late is not None and len(top_region_units))
                else None
            )
            active_doc_mask = h.doc_active
            valid_fine_mask = h.fine_counts > 0
            aspect_floor = max(bg_p95, nn_p05)

            for a_text, a_vec in zip(aspects, aspect_vecs, strict=True):
                a_unit_top = float((top_iso_vecs @ a_vec).max()) if len(top_iso_vecs) else -1.0
                if top_late_vecs is not None and len(top_late_vecs):
                    a_unit_top = max(a_unit_top, float((top_late_vecs @ a_vec).max()))
                a_doc_all = np.where(active_doc_mask, doc_vecs_f32 @ a_vec, -2.0)
                best_d_idx = int(np.argmax(a_doc_all))
                best_d_cos = float(a_doc_all[best_d_idx])
                a_fine_all = np.where(valid_fine_mask, h.fine_centroids @ a_vec, -2.0)
                best_r_idx = int(np.argmax(a_fine_all))
                best_r_cos = float(a_fine_all[best_r_idx])
                max_all = max(a_unit_top, best_d_cos, best_r_cos)
                best_other_r = int(h.doc_primary_region[best_d_idx]) if best_d_cos >= best_r_cos else best_r_idx

                if max_all < aspect_floor or max_all < (best_unit_cos - 0.16):
                    margin = max(0.0, aspect_floor - max_all)
                    asp_conf = "high" if (margin >= 0.12 and effective_scan == "exact") else ("medium" if margin >= 0.05 else "low")
                    absent_aspects.append(
                        {
                            "aspect": a_text,
                            "max_cos_top_regions": round(a_unit_top, 4),
                            "max_cos_all": round(max_all, 4),
                            "corpus_floor": round(aspect_floor, 4),
                            "confidence": asp_conf,
                            "hedged_note": f"Not found strongly in the top regions (confidence={asp_conf}; does not prove corpus-wide absence).",
                        }
                    )
                elif best_other_r >= 0 and best_other_r not in chosen_r_ids and max_all >= (a_unit_top + 0.06):
                    if best_d_cos >= best_r_cos:
                        env_other = self.envelopes[best_d_idx]
                    else:
                        med_u = int(h.fine_medoids[best_other_r])
                        if med_u >= 0:
                            env_other = self.envelopes[int(self.unit_doc_idx[med_u])]
                        elif self._region_primary_docs[best_other_r]:
                            env_other = self.envelopes[self._region_primary_docs[best_other_r][0]]
                        else:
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
                            f"Year {yr} not found in the top {len(raw_regions)} regions (which span {d_lo}..{d_hi}; "
                            f"confidence={gap_confidence}; may exist elsewhere in the corpus)."
                        )

        authority_gaps: list[str] = []
        for rr in raw_regions:
            sts = rr["statuses"]
            has_inactive_status = any(
                any(tok in k for tok in ("withdrawn", "superseded", "rescinded", "repealed"))
                for k in sts
            )
            has_active = sts.get("active", 0) > 0
            if has_inactive_status:
                lead = rr["representatives"][0]["title"][:80] if rr["representatives"] else rr["region_id"]
                w_ptrs = [f"{w['doc_id']} ({w['pointer']})" for w in rr["authority_witnesses"][:2]]
                if w_ptrs:
                    authority_gaps.append(
                        f"Region {rr['region_id']} contains withdrawn/superseded authority ({lead}); "
                        f"open supersession/authority witness {', '.join(w_ptrs)} to verify operative scope."
                    )
                elif not has_active:
                    authority_gaps.append(
                        f"Region {rr['region_id']} surfaces withdrawn/superseded authority ({lead}); "
                        f"an active replacement was not found in the top regions (confidence={gap_confidence}; "
                        "open the exact withdrawal/supersession notice before assuming a successor exists or is absent)."
                    )

        withdrawn_nearby: list[dict[str, Any]] = []
        if self.withdrawal_ledger:
            live_scores_sorted = np.sort(s_doc_live[h.doc_active])
            for w_doc_id, w_meta in sorted(self.withdrawal_ledger.items()):
                w_idx = int(w_meta["doc_idx"])
                if 0 <= w_idx < len(s_doc_raw):
                    w_score = float(s_doc_raw[w_idx])
                    better = int(len(live_scores_sorted) - np.searchsorted(live_scores_sorted, w_score, side="right"))
                    joint_rank = better + 1
                    # Require BOTH top-20 neighborhood rank AND above-background cosine so unrelated queries don't trigger vacuously!
                    if joint_rank <= 20 and w_score >= bg_p90:
                        withdrawn_nearby.append(
                            {
                                "doc_id": w_doc_id,
                                "withdrawn_at_gen": int(w_meta["withdrawn_at_gen"]),
                                "rank": joint_rank,
                                "score": round(w_score, 4),
                            }
                        )
            withdrawn_nearby.sort(key=lambda item: (item["rank"], -item["score"], item["doc_id"]))

        notes: list[str] = []
        if coverage_tier in {"weak", "sparse_or_absent"}:
            notes.append(
                f"Low top-region alignment (best_cos={best_unit_cos:.3f}, z={alignment_z:+.2f} vs bg p95={bg_p95:.3f}; "
                f"confidence={gap_confidence}): query topic was not found strongly in the top regions (never proves corpus-wide absence)."
            )
        if not (absent_aspects or outside_top_regions or temporal_gaps or authority_gaps or withdrawn_nearby or notes):
            notes.append(
                f"Top regions show coherent latent support across query aspects (gap_confidence={gap_confidence}); "
                "open pointers to verify exact clauses (OPEN_UNCALIBRATED)."
            )

        absence = AbsenceReport(
            coverage_tier=coverage_tier,
            gap_confidence=gap_confidence,
            confidence_score=confidence_score,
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
        scan_ms = (monotonic() - t_scan0) * 1000.0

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
                coarse_organization=r["coarse_organization"],
                counts=r["counts"],
                descriptors=r["descriptors"],
                types=r["types"],
                date_range=r["date_range"],
                statuses=r["statuses"],
                titles=r["titles"],
                representatives=r["representatives"],
                pointers=r["pointers"],
                authority_witnesses=r["authority_witnesses"],
                status_contrasts=r["status_contrasts"],
                sibling_regions=r["sibling_regions"],
            )
            for r in raw_regions
        ]

        total_ms = (monotonic() - t_start) * 1000.0
        llm_ms = round(float(sum_res.get("llm_ms", 0.0)), 2)
        stats = {
            "units_scored": units_scored,
            "units_total": active_unit_total,
            "docs_scored": active_doc_total,
            "docs_total": active_doc_total,
            "regions_total": int((h.fine_counts > 0).sum()),
            "coarse_regions_total": int((h.coarse_counts > 0).sum()),
            "encode_ms": round(encode_ms, 2),
            "scan_ms": round(scan_ms, 2),
            "llm_ms": llm_ms,
            "llm_calls": int(sum_res.get("llm_calls", 1 if sum_res.get("llm_model") else 0)),
            "llm_model": sum_res.get("llm_model"),
            "latency_ms": round(total_ms, 2),
            "bytes_read_from_text": 0,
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

    def map_many(
        self,
        queries: Sequence[str],
        k_regions: int = 4,
        *,
        bank: str = "default",
        scan_mode: str = "auto",
        summarizer: str | Callable[[dict[str, Any]], dict[str, Any] | str] = "none",
        max_representatives: int = 3,
        candidate_regions: int | None = None,
        pin: str | None = None,
    ) -> MultiOrientationMap:
        """Map 3-4+ query phrasings in ONE cheap batched call (1 batch encode, <=1 LLM call, separate map_cost)."""
        self._require_open()
        cleaned_queries = list(
            dict.fromkeys(clean_whitespace(q, 600) for q in queries if clean_whitespace(q, 600))
        )
        if not cleaned_queries:
            raise ValueError("map_many() requires at least one non-empty query phrasing")
        if scan_mode not in {"auto", "exact", "hierarchical"}:
            raise ValueError(f"Invalid scan_mode={scan_mode!r}; expected 'auto', 'exact', or 'hierarchical'")
        if k_regions < 1:
            raise ValueError(f"k_regions must be >= 1, got {k_regions}")
        if max_representatives < 1:
            raise ValueError(f"max_representatives must be >= 1, got {max_representatives}")
        if candidate_regions is not None and candidate_regions < 1:
            raise ValueError(f"candidate_regions must be >= 1, got {candidate_regions}")

        if pin is not None:
            if not _HEX_PIN_RE.fullmatch(pin):
                raise ValueError(f"Invalid pin prefix (expected 8..64 hex chars): {pin!r}")
            if not self.pin.startswith(pin.lower()):
                hist = Atlas.load(
                    self.atlas_dir,
                    pin=pin.lower(),
                    verify_hashes=True,
                    encoder=self._encoder,
                    device=self.device,
                )
                try:
                    return hist.map_many(
                        cleaned_queries,
                        k_regions=k_regions,
                        bank=bank,
                        scan_mode=scan_mode,
                        summarizer=summarizer,
                        max_representatives=max_representatives,
                        candidate_regions=candidate_regions,
                    )
                finally:
                    hist.close()

        t_all = monotonic()
        vec_bank, active_bank_label = self._active_bank(bank)

        # 1. Single batched encoder pass over ALL phrasings and their unique aspects!
        t_enc0 = monotonic()
        per_q_aspects = [_extract_query_aspects(q) for q in cleaned_queries]
        unique_texts: list[str] = []
        seen_t: set[str] = set()
        for q, asps in zip(cleaned_queries, per_q_aspects, strict=True):
            for s in (q, *asps):
                if s not in seen_t:
                    seen_t.add(s)
                    unique_texts.append(s)
        all_vecs = l2_normalize_np(self.encoder.encode_queries(unique_texts))
        vec_lookup = {txt: all_vecs[i] for i, txt in enumerate(unique_texts)}
        encode_ms = (monotonic() - t_enc0) * 1000.0

        # Reuse cast doc_vecs once across all phrasings.
        t_scan0 = monotonic()
        doc_vecs_f32 = self.hierarchy.doc_vecs.astype(np.float32)
        per_maps: list[OrientationMap] = []
        for q, asps in zip(cleaned_queries, per_q_aspects, strict=True):
            q_vec = vec_lookup[q]
            a_vecs = np.stack([vec_lookup[a] for a in asps], axis=0) if asps else np.zeros((0, self.dim), dtype=np.float32)
            per_maps.append(
                self._map_from_encoded(
                    query_clean=q,
                    q_vec=q_vec,
                    aspects=asps,
                    aspect_vecs=a_vecs,
                    vec_bank=vec_bank,
                    active_bank_label=active_bank_label,
                    k_regions=k_regions,
                    scan_mode=scan_mode,
                    summarizer="none",  # Never call LLM per phrasing; summarize ONCE at the end!
                    max_representatives=max_representatives,
                    candidate_regions=candidate_regions,
                    encode_ms=0.0,
                    t_start=monotonic(),
                    doc_vecs_f32=doc_vecs_f32,
                )
            )
        scan_ms = (monotonic() - t_scan0) * 1000.0

        # 2. Aggregate consensus fine regions and coarse organization overview across phrasings.
        reg_agg: dict[str, dict[str, Any]] = {}
        coarse_hits: dict[str, dict[str, Any]] = {}
        coarse_phrasing_sets: dict[str, set[int]] = defaultdict(set)
        all_witnesses: dict[str, dict[str, Any]] = {}
        all_withdrawn: dict[str, dict[str, Any]] = {}
        all_auth_notes: list[str] = []
        all_gaps: list[str] = []

        for q_idx, m in enumerate(per_maps):
            for w in m.absence.withdrawn_nearby:
                prev_w = all_withdrawn.get(w["doc_id"])
                if prev_w is None or w["rank"] < prev_w["rank"]:
                    all_withdrawn[w["doc_id"]] = dict(w)
            for g in m.absence.authority_gaps:
                if g not in all_auth_notes:
                    all_auth_notes.append(g)
            for g in m.absence.temporal_gaps:
                if g not in all_gaps:
                    all_gaps.append(g)
            for asp in m.absence.absent_aspects:
                note = f"'{asp['aspect']}' (max_cos={asp['max_cos_all']:.2f} vs floor={asp['corpus_floor']:.2f}, conf={asp.get('confidence', 'low')})"
                if note not in all_gaps:
                    all_gaps.append(note)
            for r in m.regions:
                for aw in r.authority_witnesses:
                    all_witnesses.setdefault(aw["doc_id"], aw)
                rec = reg_agg.get(r.region_id)
                if rec is None:
                    d = r.to_dict()
                    d["phrasing_hits"] = 1
                    d["phrasing_indices"] = [q_idx]
                    d["best_score"] = r.score
                    reg_agg[r.region_id] = d
                else:
                    rec["phrasing_hits"] += 1
                    rec["phrasing_indices"].append(q_idx)
                    if r.score > rec["best_score"]:
                        rec["best_score"] = r.score
                        rec["score"] = r.score
                        rec["representatives"] = list(r.representatives)
                        rec["pointers"] = list(r.pointers)
                c_id = r.parent_region_id
                coarse_phrasing_sets[c_id].add(q_idx)
                if c_id not in coarse_hits:
                    co = dict(r.coarse_organization)
                    co["phrasing_hits"] = len(coarse_phrasing_sets[c_id])
                    co["best_coarse_cos"] = float(r.descriptors.get("coarse_cos", 0.0))
                    co["member_regions"] = [r.region_id]
                    coarse_hits[c_id] = co
                else:
                    co = coarse_hits[c_id]
                    if r.region_id not in co["member_regions"]:
                        co["member_regions"].append(r.region_id)
                    co["phrasing_hits"] = len(coarse_phrasing_sets[c_id])
                    co["best_coarse_cos"] = max(co["best_coarse_cos"], float(r.descriptors.get("coarse_cos", 0.0)))

        consensus_regions = sorted(
            reg_agg.values(),
            key=lambda x: (-int(x["phrasing_hits"]), -float(x["best_score"]), x["region_id"]),
        )[: max(k_regions, 6)]
        coarse_overview = sorted(
            coarse_hits.values(),
            key=lambda x: (-int(x["phrasing_hits"]), -float(x["best_coarse_cos"]), x["coarse_id"]),
        )[:5]

        tier_rank = {"strong": 3, "moderate": 2, "weak": 1, "sparse_or_absent": 0}
        best_map = max(per_maps, key=lambda m: (tier_rank.get(m.absence.coverage_tier, 0), m.absence.best_unit_cos))
        absence_summary = {
            "best_coverage_tier": best_map.absence.coverage_tier,
            "best_unit_cos": best_map.absence.best_unit_cos,
            "gap_confidence": best_map.absence.gap_confidence,
            "epistemic_status": "OPEN_UNCALIBRATED",
            "withdrawn_nearby": sorted(all_withdrawn.values(), key=lambda x: (x["rank"], x["doc_id"])),
            "authority_witnesses": list(all_witnesses.values())[:5],
            "authority_notes": all_auth_notes[:5],
            "not_found_in_top_regions": all_gaps[:6],
        }

        multi_facts = {
            "corpus_id": self.corpus_id,
            "queries": cleaned_queries,
            "coarse_overview": coarse_overview,
            "consensus_regions": consensus_regions,
            "absence_summary": absence_summary,
        }
        sum_res = render_multi_summary(multi_facts, summarizer=summarizer)
        labels = sum_res["region_labels"]
        for cr in consensus_regions:
            cr["label"] = labels.get(cr["region_id"], cr.get("label") or cr["region_id"])

        total_ms = (monotonic() - t_all) * 1000.0
        llm_ms = round(float(sum_res.get("llm_ms", 0.0)), 2)
        map_cost = {
            "queries_batched": len(cleaned_queries),
            "unique_texts_encoded": len(unique_texts),
            "encode_ms": round(encode_ms, 2),
            "scan_ms": round(scan_ms, 2),
            "llm_ms": llm_ms,
            "llm_calls": int(sum_res.get("llm_calls", 1 if sum_res.get("llm_model") else 0)),
            "llm_model": sum_res.get("llm_model"),
            "total_ms": round(total_ms, 2),
            "units_scored_total": sum(int(m.stats.get("units_scored", 0)) for m in per_maps),
            "bytes_read_from_text": 0,
        }
        if "llm_error" in sum_res:
            map_cost["llm_error"] = sum_res["llm_error"]
        stats = dict(map_cost)
        stats["consensus_regions"] = len(consensus_regions)
        stats["coarse_regions_hit"] = len(coarse_overview)

        lines = [
            f"ATLAS MULTI-PHRASING ORIENTATION | corpus={self.corpus_id} | pin={self.pin[:12]} (gen={self.generation}) | "
            f"phrasings={len(cleaned_queries)} | bank={active_bank_label} | scan={per_maps[0].scan_mode}",
            f"Summary: {sum_res['summary']}",
            "",
            "Phrasings:",
            *(f"  P{i + 1}: {q}" for i, q in enumerate(cleaned_queries)),
            "",
            "Coarse Organization Overview (Super-Regions):",
        ]
        for co in coarse_overview:
            iss = ", ".join(f"{k}({v})" for k, v in list((co.get("issuers") or {}).items())[:3]) or "mixed"
            fams = ", ".join(f"{k}({v})" for k, v in list((co.get("types") or {}).items())[:3]) or "mixed"
            sts = ", ".join(f"{k}({v})" for k, v in list((co.get("statuses") or {}).items())[:3]) or "unspecified"
            dr = co.get("date_range") or {}
            dstr = f"{dr.get('min', '')}..{dr.get('max', '')}".strip(".") or "undated"
            lines.append(
                f"- [{co['coarse_id']}] issuers={iss} | families={fams} | dates={dstr} | status={sts} | "
                f"{co['doc_count']} docs | cos={co['best_coarse_cos']:.3f} | regions={','.join(co['member_regions'][:4])}"
            )
        lines.append("")
        lines.append("Consensus Regions:")
        for idx_r, cr in enumerate(consensus_regions, 1):
            types_str = ", ".join(f"{k} ({v})" for k, v in list((cr.get("types") or {}).items())[:3]) or "unspecified"
            sts_str = ", ".join(f"{k} ({v})" for k, v in list((cr.get("statuses") or {}).items())[:3]) or "unspecified"
            dr = cr.get("date_range") or {}
            dstr = f"{dr.get('min', '')}..{dr.get('max', '')}".strip(".") or "undated"
            lines.append(
                f"{idx_r}. [{cr['region_id']} / {cr['parent_region_id']}] {cr['label']} "
                f"(phrasings={cr['phrasing_hits']}/{len(cleaned_queries)}, score={cr['score']:.3f}) | "
                f"Types: {types_str} | Dates: {dstr} | Status: {sts_str}"
            )
            for rep in (cr.get("representatives") or [])[:2]:
                lines.append(
                    f"   - {rep['title']} ({rep['type']}, {rep['date'] or 'undated'}, {rep['status']}, "
                    f"cos={rep['unit_score']:.3f}) -> {rep['pointer']}"
                )
            for aw in (cr.get("authority_witnesses") or [])[:2]:
                lines.append(
                    f"   ! Authority witness ({aw['role']}): {aw['title']} ({aw['date'] or 'undated'}, {aw['status']}) -> {aw['pointer']}"
                )
        lines.append("")
        lines.append(
            f"Top-Region Gap Notes (confidence={absence_summary['gap_confidence']}; OPEN_UNCALIBRATED—never proves corpus-wide absence):"
        )
        for wd in absence_summary["withdrawn_nearby"][:3]:
            lines.append(
                f"- Withdrawn nearby at this pin (ID only): {wd['doc_id']} (withdrawn_at_gen={wd['withdrawn_at_gen']}, rank={wd['rank']})"
            )
        for an in absence_summary["authority_notes"][:4]:
            lines.append(f"- Authority/status note: {an}")
        for g in absence_summary["not_found_in_top_regions"][:4]:
            lines.append(f"- Not found strongly in top regions: {g}")
        lines.append(
            f"Map Cost: encode={map_cost['encode_ms']:.1f}ms, scan={map_cost['scan_ms']:.1f}ms, "
            f"llm={map_cost['llm_ms']:.1f}ms ({map_cost['llm_calls']} call), total={map_cost['total_ms']:.1f}ms, text_bytes_read=0"
        )

        return MultiOrientationMap(
            queries=cleaned_queries,
            corpus_id=self.corpus_id,
            version_pin=self.pin,
            generation=self.generation,
            encoder=self.encoder_name,
            bank=active_bank_label,
            scan_mode=per_maps[0].scan_mode,
            text="\n".join(lines),
            summary=sum_res["summary"],
            maps=per_maps,
            consensus_regions=consensus_regions,
            coarse_overview=coarse_overview,
            absence_summary=absence_summary,
            map_cost=map_cost,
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
            co = r.coarse_organization or {}
            types_str = ", ".join(f"{k} ({v})" for k, v in list(r.types.items())[:4]) or "unspecified"
            status_str = ", ".join(f"{k} ({v})" for k, v in list(r.statuses.items())[:4]) or "unspecified"
            dmin, dmax = r.date_range.get("min", ""), r.date_range.get("max", "")
            date_str = f"{dmin}..{dmax}" if (dmin and dmax and dmin != dmax) else (dmin or "undated")
            co_iss = ", ".join(f"{k}({v})" for k, v in list((co.get("issuers") or {}).items())[:3])
            co_fam = ", ".join(f"{k}({v})" for k, v in list((co.get("types") or {}).items())[:3])
            lines.append(
                f"{r.rank}. [{r.region_id} / {r.parent_region_id}] {r.label} "
                f"(score={r.score:.3f}, max_cos={d['max_unit_cos']:.3f}, centroid={d['centroid_cos']:.3f}, "
                f"cohesion={d['cohesion']:.2f}, spread={d['dispersion']:.2f})"
            )
            if co_iss or co_fam:
                lines.append(
                    f"   Coarse Org ({r.parent_region_id}, {c['coarse_docs']} docs): "
                    + (f"issuers={co_iss} | " if co_iss else "")
                    + (f"families={co_fam}" if co_fam else "")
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
            for aw in r.authority_witnesses:
                lines.append(
                    f"   ! Authority witness ({aw['role']}): {aw['title']} "
                    f"({aw['doc_type']}, {aw['date'] or 'undated'}, {aw['status']}) -> {aw['pointer']}"
                )
            for contrast in r.status_contrasts:
                lines.append(
                    f"   * Status contrast: {contrast['title']} ({contrast['status']}, {contrast['date'] or 'undated'}, "
                    f"cos={contrast['unit_score']:.3f}) -> {contrast['pointer']}"
                )
            if r.sibling_regions:
                sib_str = ", ".join(f"{s['region_id']} (cos={s['cosine']:.2f})" for s in r.sibling_regions)
                lines.append(f"   Adjacent unexplored: {sib_str}")

        lines.append("")
        lines.append(
            f"Top-Region Gap Notes (confidence={absence.gap_confidence}, {absence.epistemic_status}—never proves corpus-wide absence):"
        )
        lines.append(
            f"- Alignment: {absence.coverage_tier} (best_cos={absence.best_unit_cos:.3f}, "
            f"z={absence.alignment_z:+.2f} vs corpus bg p95={absence.corpus_bg_p95:.3f})"
        )
        for item in absence.withdrawn_nearby:
            lines.append(
                f"- Withdrawn nearby at this pin (ID only): {item['doc_id']} "
                f"(withdrawn_at_gen={item['withdrawn_at_gen']}, joint_rank={item['rank']}, cos={item['score']:.3f})"
            )
        for msg in absence.authority_gaps:
            lines.append(f"- Authority/status note: {msg}")
        for msg in absence.temporal_gaps:
            lines.append(f"- Temporal note: {msg}")
        for asp in absence.absent_aspects:
            lines.append(
                f"- Not found strongly in top regions: '{asp['aspect']}' "
                f"(max_cos={asp['max_cos_all']:.3f} vs floor={asp['corpus_floor']:.3f}, confidence={asp.get('confidence', absence.gap_confidence)})"
            )
        for out in absence.outside_top_regions:
            lines.append(
                f"- Stronger match outside top regions: '{out['aspect']}' in {out['suggested_region']} "
                f"({out['suggested_doc']}, cos={out['max_cos_outside']:.3f} vs {out['max_cos_top_regions']:.3f})"
            )
        for note in absence.notes:
            lines.append(f"- Note: {note}")
        return "\n".join(lines)

    def _active_rfc_obsoletes(
        self, active_envelopes: list[DocumentEnvelope], add_raw: list[dict[str, Any]]
    ) -> dict[str, list[str]]:
        pairs: list[tuple[str, str]] = [(r["doc_id"], r["text"]) for r in add_raw]
        for env in active_envelopes:
            blob = self._get_blob(env.source_bank)
            raw = bytes(blob[env.blob_start : env.blob_end])
            if len(raw) != env.bytes or bytes_sha256(raw) != env.sha256:
                raise IntegrityError(f"Pinned RFC source SHA-256 verification failed during update for {env.doc_id!r}")
            pairs.append((env.doc_id, raw.decode("utf-8")))
        return detect_obsoleted_rfcs_map(pairs)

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
        self._require_open()
        if self.bank_isolated is None:
            raise RuntimeError("Atlas was loaded with load_vectors=False; reload with vectors to run update()")
        check_ram_guard(declared_additional_gb=2.0, admission=True)
        t0 = monotonic()

        # Bind expected_pin strictly to self.pin so a stale Atlas instance can never compute deltas from stale state!
        if expected_pin is not None and expected_pin != self.pin:
            raise StalePinError(
                f"Caller expected_pin {expected_pin!r} does not match this Atlas instance's pin {self.pin!r}"
            )
        expected = self.pin

        remove_ids = list(dict.fromkeys(str(x) for x in (remove or ())))
        add_raw = _normalize_doc_inputs(add or (), reject_empty=True)
        if not remove_ids and not add_raw:
            raise ValueError("update() requires at least one document in 'add' or 'remove'")

        # Pre-validate that every added/replacement document yields >= 1 indexable unit BEFORE retiring anything.
        add_doc_ids = {r["doc_id"] for r in add_raw}
        if len(add_doc_ids) != len(add_raw):
            raise ValueError("Duplicate doc_ids inside update(add=...)")
        for row in add_raw:
            if not _segment_text(row["text"], row.get("turn_spans") or ()):
                raise ValueError(f"Added document {row['doc_id']!r} produced zero indexable units")

        live_pin, _ = _read_manifest(self.db_path, pin=None)
        if live_pin != expected:
            raise StalePinError(f"Expected parent pin {expected!r}, live head is {live_pin!r}")

        new_gen = self.generation + 1
        new_envelopes = list(self.envelopes)
        new_ledger = dict(self.withdrawal_ledger)
        removed_doc_indices: list[int] = []
        added_doc_indices: list[int] = []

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

        for row in add_raw:
            did = row["doc_id"]
            if did in self.env_by_doc_id and did not in remove_ids:
                old_env = self.env_by_doc_id[did]
                removed_doc_indices.append(old_env.doc_idx)
            new_ledger.pop(did, None)

        segments = [dict(s) for s in self.manifest["segments"]]
        u_doc_idx = self.unit_doc_idx
        u_sb = self.unit_start_byte
        u_eb = self.unit_end_byte
        delta_dir_created: Path | None = None
        child_bank_iso: SegmentedVectorBank | None = None
        child_bank_late: SegmentedVectorBank | None = None
        committed = False

        try:
            prev_active_envs = [e for e in self.envelopes if self.hierarchy.doc_active[e.doc_idx]]
            surviving_active_envs = [
                e for e in prev_active_envs if e.doc_idx not in set(removed_doc_indices)
            ]
            prev_obsoleted_map = (
                self._active_rfc_obsoletes(prev_active_envs, []) if self.corpus_kind == "rfc" else {}
            )
            obsoleted_map = (
                self._active_rfc_obsoletes(surviving_active_envs, add_raw) if self.corpus_kind == "rfc" else {}
            )
            unobsoleted_rfcs = set(prev_obsoleted_map.keys()) - set(obsoleted_map.keys())

            # Re-verify inherited segment vector banks against pinned digests before building child hierarchy!
            for seg in segments:
                vpath = checked_path(_resolve_segment_path(self.atlas_dir, seg["vectors_path"]), must_exist=True)
                if file_sha256(vpath) != seg["vectors_sha256"]:
                    raise IntegrityError(f"Inherited vector bank SHA-256 mismatch during update: {vpath}")
                if seg.get("late_vectors_path"):
                    lpath = checked_path(_resolve_segment_path(self.atlas_dir, seg["late_vectors_path"]), must_exist=True)
                    if file_sha256(lpath) != seg["late_vectors_sha256"]:
                        raise IntegrityError(f"Inherited late vector bank SHA-256 mismatch during update: {lpath}")

            if add_raw:
                start_doc_idx = len(new_envelopes)
                start_unit_idx = len(self.bank_isolated)
                delta_name = f"delta_g{new_gen:04d}_{json_sha256([r['doc_id'] for r in add_raw])[:8]}_{secrets.token_hex(3)}"
                delta_dir_created = self.atlas_dir / "deltas" / delta_name
                seg_meta, added_envs, d_udoc, d_usb, d_ueb = _stage_and_encode_segment(
                    delta_dir_created,
                    add_raw,
                    corpus_kind=self.corpus_kind,
                    encoder=self.encoder,
                    encode_late=(self.bank_late is not None),
                    start_doc_idx=start_doc_idx,
                    start_unit_idx=start_unit_idx,
                    source_bank_name=delta_name,
                    obsoleted_rfcs=obsoleted_map,
                    require_all_nonempty=True,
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

            # Always instantiate independent memmap banks for the child so parent/child close orders are independent!
            vec_paths = [_resolve_segment_path(self.atlas_dir, s["vectors_path"]) for s in segments]
            child_bank_iso = SegmentedVectorBank.from_paths(vec_paths, dim=self.dim)
            if self.bank_late is not None and all(s.get("late_vectors_path") for s in segments):
                late_paths = [_resolve_segment_path(self.atlas_dir, s["late_vectors_path"]) for s in segments]
                child_bank_late = SegmentedVectorBank.from_paths(late_paths, dim=self.dim)

            doc_unit_starts = np.asarray([e.unit_start for e in new_envelopes], dtype=np.int32)
            doc_unit_ends = np.asarray([e.unit_end for e in new_envelopes], dtype=np.int32)
            primary_bank = child_bank_late if (self.default_bank == "late" and child_bank_late is not None) else child_bank_iso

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

            final_envelopes: list[DocumentEnvelope] = []
            for e in new_envelopes:
                ed = e.to_dict()
                ed["superseded_by"] = e.superseded_by
                ed["primary_region"] = int(new_hierarchy.doc_primary_region[e.doc_idx])
                ed["coarse_region"] = (
                    int(new_hierarchy.fine_to_coarse[new_hierarchy.doc_primary_region[e.doc_idx]])
                    if new_hierarchy.doc_primary_region[e.doc_idx] >= 0
                    else -1
                )
                # Refresh RFC supersession status + superseded_by witness links.
                # Non-reinstatement invariant: withdrawing an Obsoletes witness NEVER reinstates a superseded RFC to active!
                if self.corpus_kind == "rfc" and new_hierarchy.doc_active[e.doc_idx]:
                    m_rfc = _RFC_NUM_RE.search(e.title) or _RFC_NUM_RE.search(e.ref_no)
                    if m_rfc:
                        rnum = m_rfc.group(1)
                        if rnum in obsoleted_map:
                            ed["status"] = "superseded"
                            ed["superseded_by"] = tuple(
                                w for w in obsoleted_map[rnum] if w != e.doc_id
                            )[:4]
                        elif rnum in unobsoleted_rfcs and e.superseded_by:
                            # Remove only withdrawn witnesses; preserve 'superseded' status (non-reinstatement rule).
                            ed["superseded_by"] = ()
                final_envelopes.append(DocumentEnvelope(**ed))

            ev_label = event or f"update(+{len(added_doc_indices)}/-{len(removed_doc_indices)})"
            child_atlas, committed = self._finalize_commit(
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
                bank_isolated=child_bank_iso,
                bank_late=child_bank_late,
                encoder_obj=self._encoder,
                device=self.device,
                build_wall_s=round(monotonic() - t0, 3),
            )
            return child_atlas
        except Exception:
            if not committed:
                if child_bank_iso is not None:
                    child_bank_iso.close()
                if child_bank_late is not None:
                    child_bank_late.close()
                if delta_dir_created is not None:
                    shutil.rmtree(delta_dir_created, ignore_errors=True)
            raise


# ---------------------------------------------------------------------------
# Top-level module API: build, load, map, open (and open_pointer), update
# ---------------------------------------------------------------------------

def build(source: str | Path | Any, out_dir: str | Path, **kwargs: Any) -> Atlas:
    return Atlas.build(source, out_dir, **kwargs)


def load(atlas_dir: str | Path, **kwargs: Any) -> Atlas:
    return Atlas.load(atlas_dir, **kwargs)


def map_query(
    atlas_or_dir: Atlas | str | Path,
    query: str,
    k_regions: int = 5,
    *,
    pin: str | None = None,
    encoder: BaseEncoder | Callable | None = None,
    device: str = "cpu",
    verify_vectors: bool = True,
    **kwargs: Any,
) -> OrientationMap:
    if isinstance(atlas_or_dir, Atlas):
        return atlas_or_dir.map(query, k_regions=k_regions, pin=pin, **kwargs)
    with Atlas.load(
        atlas_or_dir,
        pin=pin,
        verify_hashes=True,
        verify_vectors=verify_vectors,
        encoder=encoder,
        device=device,
    ) as loaded:
        return loaded.map(query, k_regions=k_regions, **kwargs)


def map_many(
    atlas_or_dir: Atlas | str | Path,
    queries: Sequence[str],
    k_regions: int = 4,
    *,
    pin: str | None = None,
    encoder: BaseEncoder | Callable | None = None,
    device: str = "cpu",
    verify_vectors: bool = True,
    **kwargs: Any,
) -> MultiOrientationMap:
    if isinstance(atlas_or_dir, Atlas):
        return atlas_or_dir.map_many(queries, k_regions=k_regions, pin=pin, **kwargs)
    with Atlas.load(
        atlas_or_dir,
        pin=pin,
        verify_hashes=True,
        verify_vectors=verify_vectors,
        encoder=encoder,
        device=device,
    ) as loaded:
        return loaded.map_many(queries, k_regions=k_regions, **kwargs)


def open_pointer(
    atlas_or_dir: Atlas | str | Path,
    pointer: str | dict[str, Any],
    *,
    pin: str | None = None,
    **kwargs: Any,
) -> OpenedSpan:
    if isinstance(atlas_or_dir, Atlas):
        return atlas_or_dir.open(pointer, pin=pin, **kwargs)
    # Extract pin from pointer URI/dict when not passed explicitly so an intact historical pin loads directly!
    target_pin = pin
    if target_pin is None:
        if isinstance(pointer, dict):
            if pointer.get("pin"):
                target_pin = str(pointer["pin"])
            else:
                raw_uri = pointer.get("pointer_uri") or pointer.get("pointer")
                if isinstance(raw_uri, str):
                    m = _POINTER_URI_RE.fullmatch(raw_uri.strip())
                    if m:
                        target_pin = m.group(2)
        elif isinstance(pointer, str):
            m = _POINTER_URI_RE.fullmatch(pointer.strip())
            if m:
                target_pin = m.group(2)
    with Atlas.load(
        atlas_or_dir, pin=target_pin, verify_hashes=True, verify_vectors=False, load_vectors=False
    ) as loaded:
        return loaded.open(pointer, pin=pin, **kwargs)


def update(
    atlas_or_dir: Atlas | str | Path,
    *,
    encoder: BaseEncoder | Callable | None = None,
    device: str = "cpu",
    **kwargs: Any,
) -> Atlas:
    if isinstance(atlas_or_dir, Atlas):
        return atlas_or_dir.update(**kwargs)
    with Atlas.load(atlas_or_dir, verify_hashes=True, encoder=encoder, device=device) as loaded:
        return loaded.update(**kwargs)
