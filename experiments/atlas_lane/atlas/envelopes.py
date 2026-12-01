"""Document envelope extraction and date/status normalization for Atlas v1.

Envelopes hold structured readout custody metadata (title, type, date, status, ref_no,
superseded_by, source pin) stored alongside their latent region. They are NEVER used
for latent vector ranking or clustering.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
import re
from typing import Any

from .safety import allowed_path, allowed_title, read_jsonl

ICICI_ROOT = Path("C:/corpus-data/icici-demo")

_MONTHS = {
    "jan": 1, "january": 1,
    "feb": 2, "february": 2,
    "mar": 3, "march": 3,
    "apr": 4, "april": 4,
    "may": 5,
    "jun": 6, "june": 6,
    "jul": 7, "july": 7,
    "aug": 8, "august": 8,
    "sep": 9, "sept": 9, "september": 9,
    "oct": 10, "october": 10,
    "nov": 11, "november": 11,
    "dec": 12, "december": 12,
}

_ISO_DATE_RE = re.compile(r"(?<!\d)(\d{4})-(\d{2})-(\d{2})(?!\d)")
_ISO_YM_RE = re.compile(r"(?<!\d)(\d{4})-(\d{2})(?!\d)")
_MDY_RE = re.compile(r"\b([A-Za-z]{3,9})\s+(\d{1,2}),?\s+(\d{4})\b")
_DMY_RE = re.compile(r"\b(\d{1,2})\s+([A-Za-z]{3,9}),?\s+(\d{4})\b")
_MY_RE = re.compile(r"\b([A-Za-z]{3,9})\s+(\d{4})\b")
_DATE_FIELD_RE = re.compile(
    r"^(?:(?:document|issue|effective|publication|revision|last updated|release)\s+date|date|effective from)\s*:\s*(.+)$",
    re.I,
)
_STATUS_FIELD_RE = re.compile(r"^(?:document\s+)?status\s*:\s*(.+)$", re.I)
_STATUS_MARKER_RE = re.compile(
    r"^(withdrawn|rescinded|superseded|repealed)(?:\s+(?:with effect|w\.e\.f\.|as of|by|on)\b|[.:]?$)",
    re.I,
)
_CIRCULAR_RE = re.compile(
    r"^(?:(?:(?:Document|Circular|Instrument|Notification)\s+(?:code|id|no\.?|number))\s*:\s*(.+)|((?:RBI|SEBI|IRDAI|NPCI|MCB)/[A-Z0-9./-]+))$",
    re.I,
)
_OBSOLETES_RE = re.compile(r"(?m)^Obsoletes:\s*([0-9,\s]+)\b")
_RFC_NUM_RE = re.compile(r"\bRFC\s*(\d{3,5})\b", re.I)

_ICICI_PREFIX_TYPES = (
    ("rbi-md-", "RBI direction"),
    ("rbi-notif-", "RBI notification"),
    ("rbi-bul-", "RBI bulletin"),
    ("rbi-press-", "RBI press release"),
    ("int-sop-", "bank SOP"),
    ("int-add-", "bank addendum"),
    ("int-pol-", "bank policy"),
    ("int-bc-", "branch circular"),
    ("int-kb-", "bank KB entry"),
    ("int-case-", "bank training case"),
    ("fiu-", "FIU document"),
    ("bis-", "BIS document"),
    ("eba-", "EBA document"),
    ("fatf-", "FATF document"),
)

_CODE_EXT_TYPES = {
    ".py": "python module",
    ".md": "markdown doc",
    ".rst": "documentation",
    ".txt": "text file",
    ".sh": "shell script",
    ".ps1": "powershell script",
    ".json": "json config",
    ".jsonl": "jsonl data",
    ".yaml": "yaml config",
    ".yml": "yaml config",
    ".toml": "toml config",
    ".js": "javascript module",
    ".ts": "typescript module",
    ".c": "c source",
    ".cpp": "cpp source",
    ".h": "c/cpp header",
    ".rs": "rust module",
    ".go": "go module",
    ".sql": "sql script",
}


def clean_whitespace(text: str, cap: int = 200) -> str:
    return " ".join((text or "").split())[:cap]


def _valid_ymd(y: int, mo: int, d: int) -> str:
    if not (1900 <= y <= 2100):
        return ""
    try:
        return datetime(y, mo, d).strftime("%Y-%m-%d")
    except ValueError:
        return ""


def normalize_date(raw: str) -> str:
    """Normalize valid date strings into ISO YYYY-MM-DD / YYYY-MM without truncating months."""
    value = clean_whitespace(raw, 80)
    if not value:
        return ""
    m = _ISO_DATE_RE.search(value)
    if m:
        return _valid_ymd(int(m.group(1)), int(m.group(2)), int(m.group(3)))
    m = _MDY_RE.search(value)
    if m:
        mo = _MONTHS.get(m.group(1).lower())
        return _valid_ymd(int(m.group(3)), mo, int(m.group(2))) if mo else ""
    m = _DMY_RE.search(value)
    if m:
        mo = _MONTHS.get(m.group(2).lower())
        return _valid_ymd(int(m.group(3)), mo, int(m.group(1))) if mo else ""
    m = _ISO_YM_RE.search(value)
    if m:
        y, mo = int(m.group(1)), int(m.group(2))
        if 1900 <= y <= 2100 and 1 <= mo <= 12:
            return f"{y:04d}-{mo:02d}"
        return ""
    m = _MY_RE.search(value)
    if m:
        mo, y = _MONTHS.get(m.group(1).lower()), int(m.group(2))
        if mo and 1900 <= y <= 2100:
            return f"{y:04d}-{mo:02d}"
        return ""
    for fmt in ("%d/%m/%Y", "%m/%d/%Y", "%Y/%m/%d"):
        try:
            dt = datetime.strptime(value[:10], fmt)
            if 1900 <= dt.year <= 2100:
                return dt.strftime("%Y-%m-%d")
        except ValueError:
            pass
    return ""


def infer_code_type(doc_id: str, source: str) -> str:
    p = Path(source or doc_id)
    name_low = p.name.casefold()
    ext = p.suffix.casefold()
    if ext == ".py" and (name_low.startswith("test_") or name_low.endswith("_test.py") or "tests" in p.parts):
        return "python test"
    return _CODE_EXT_TYPES.get(ext, "source file")


def infer_icici_type(doc_id: str, manifest_row: dict[str, Any] | None = None) -> str:
    low = doc_id.casefold()
    for prefix, kind in _ICICI_PREFIX_TYPES:
        if low.startswith(prefix):
            return kind
    if manifest_row:
        coll = clean_whitespace(str(manifest_row.get("collection") or ""), 48)
        src = clean_whitespace(str(manifest_row.get("source") or ""), 24)
        if coll and src:
            return f"{src} {coll}"
        if coll:
            return coll
        if src:
            return src
    return "regulatory document"


@dataclass(frozen=True)
class DocumentEnvelope:
    doc_idx: int
    doc_id: str
    title: str
    doc_type: str
    date: str
    status: str
    source: str
    sha256: str
    bytes: int
    unit_start: int
    unit_end: int
    blob_start: int
    blob_end: int
    ref_no: str = ""
    superseded_by: tuple[str, ...] = ()
    primary_region: int = -1
    coarse_region: int = -1
    source_bank: str = "base"  # "base" or delta filename

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["superseded_by"] = list(self.superseded_by)
        return d

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "DocumentEnvelope":
        return cls(
            doc_idx=int(data["doc_idx"]),
            doc_id=str(data["doc_id"]),
            title=str(data.get("title", "")),
            doc_type=str(data.get("doc_type", "document")),
            date=str(data.get("date", "")),
            status=str(data.get("status", "active")),
            source=str(data.get("source", "")),
            sha256=str(data["sha256"]),
            bytes=int(data["bytes"]),
            unit_start=int(data["unit_start"]),
            unit_end=int(data["unit_end"]),
            blob_start=int(data["blob_start"]),
            blob_end=int(data["blob_end"]),
            ref_no=str(data.get("ref_no", "")),
            superseded_by=tuple(data.get("superseded_by") or ()),
            primary_region=int(data.get("primary_region", -1)),
            coarse_region=int(data.get("coarse_region", -1)),
            source_bank=str(data.get("source_bank", "base")),
        )


def load_icici_catalog(icici_root: Path = ICICI_ROOT) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]], set[str]]:
    """Load ICICI manifest, supersession metadata, and admissible doc_id set."""
    manifest_rows = read_jsonl(icici_root / "manifest.jsonl")
    sup_path = icici_root / "supersession.jsonl"
    sup_rows = read_jsonl(sup_path) if sup_path.is_file() else []
    manifest = {r["doc_id"]: r for r in manifest_rows}
    supersession = {r["doc_id"]: r for r in sup_rows}
    admissible = {
        doc_id
        for doc_id, row in manifest.items()
        if row.get("text_path")
        and allowed_path(icici_root / row["text_path"])
        and allowed_title(row.get("title", ""))
    }
    return manifest, supersession, admissible


def extract_header_metadata(text: str, title: str = "") -> tuple[str, str, str]:
    """Best-effort generic header extraction (date, status, ref_no) from the opening 4KB of text."""
    lines = [ln.strip() for ln in text[:4096].splitlines() if ln.strip()][:28]
    date = ""
    status = ""
    ref_no = ""
    for ln in lines:
        if not date:
            m = _DATE_FIELD_RE.match(ln)
            if m:
                date = normalize_date(m.group(1))
        if not status:
            m = _STATUS_FIELD_RE.match(ln)
            if m:
                status = clean_whitespace(m.group(1), 64).lower()
            else:
                m2 = _STATUS_MARKER_RE.match(ln)
                if m2:
                    status = m2.group(1).lower()
        if not ref_no:
            m = _CIRCULAR_RE.match(ln)
            if m:
                ref_no = clean_whitespace(m.group(1) or m.group(2) or "", 64)
    if not date and title:
        date = normalize_date(title)
    return date, status, ref_no


def build_envelope_for_doc(
    *,
    corpus_kind: str,
    doc_idx: int,
    doc_id: str,
    title: str,
    source: str,
    sha256_hex: str,
    n_bytes: int,
    unit_start: int,
    unit_end: int,
    blob_start: int,
    blob_end: int,
    text_head: str = "",
    explicit_type: str = "",
    explicit_date: str = "",
    explicit_status: str = "",
    explicit_ref_no: str = "",
    icici_manifest: dict[str, dict[str, Any]] | None = None,
    icici_supersession: dict[str, dict[str, Any]] | None = None,
    obsoleted_rfcs: set[str] | None = None,
    source_bank: str = "base",
) -> DocumentEnvelope:
    """Create a normalized DocumentEnvelope for any supported corpus family."""
    clean_title = clean_whitespace(title or doc_id, 180)
    doc_type = explicit_type
    date = normalize_date(explicit_date) if explicit_date else ""
    status = clean_whitespace(explicit_status, 64)
    ref_no = clean_whitespace(explicit_ref_no, 64)
    superseded_by: tuple[str, ...] = ()

    if corpus_kind.startswith("dolphin"):
        doc_type = doc_type or "diary entry"
        date = date or normalize_date(title) or normalize_date(text_head[:128])
        status = status or "recorded"
        if date and clean_title.startswith(date):
            clean_title = f"session {doc_id} ({clean_title[:16]})"
    elif corpus_kind.startswith("icici"):
        mrow = (icici_manifest or {}).get(doc_id)
        srow = (icici_supersession or {}).get(doc_id)
        if mrow:
            clean_title = clean_whitespace(mrow.get("title") or clean_title, 180)
            date = date or normalize_date(mrow.get("doc_date", ""))
            ref_no = ref_no or clean_whitespace(str(mrow.get("ref_no") or ""), 64)
            base_status = clean_whitespace(str(mrow.get("status") or "active"), 48).lower()
            if srow and srow.get("derived_status") and srow["derived_status"] != base_status:
                status = status or f"{base_status}; {srow['derived_status']} (derived)"
            else:
                status = status or base_status
            if srow and srow.get("superseded_by"):
                superseded_by = tuple(dict.fromkeys(str(x) for x in srow["superseded_by"][:4]))
        doc_type = doc_type or infer_icici_type(doc_id, mrow)
        if not date or not status:
            h_date, h_status, h_ref = extract_header_metadata(text_head, clean_title)
            date = date or h_date
            status = status or h_status or "active"
            ref_no = ref_no or h_ref
    elif corpus_kind.startswith("musique"):
        doc_type = doc_type or "reference passage"
        status = status or "active"
    elif corpus_kind.startswith("code"):
        doc_type = doc_type or infer_code_type(doc_id, source)
        clean_title = clean_whitespace(doc_id, 180)
        if not date and text_head:
            h_date, _, _ = extract_header_metadata(text_head, clean_title)
            date = h_date
        status = status or "active"
    elif corpus_kind.startswith("rfc"):
        rfc_match = _RFC_NUM_RE.search(clean_title) or _RFC_NUM_RE.search(text_head[:512])
        rfc_num = rfc_match.group(1) if rfc_match else ""
        if not date:
            if rfc_num == "7234":
                date = "2014-06"
            elif rfc_num in {"9110", "9111"}:
                date = "2022-06"
            else:
                h_date, _, _ = extract_header_metadata(text_head, clean_title)
                date = h_date
        if not doc_type:
            if "header" in clean_title.lower() or doc_id == "supersession":
                doc_type = "RFC header"
            elif rfc_num:
                doc_type = "RFC section"
            else:
                doc_type = "fixture notice"
        if not status:
            if rfc_num and obsoleted_rfcs and rfc_num in obsoleted_rfcs:
                status = "superseded"
            else:
                status = "active"
        if rfc_num and not ref_no:
            ref_no = f"RFC {rfc_num}"
    else:
        h_date, h_status, h_ref = extract_header_metadata(text_head, clean_title)
        doc_type = doc_type or (infer_code_type(doc_id, source) if Path(source or doc_id).suffix else "document")
        date = date or h_date
        status = status or h_status or "active"
        ref_no = ref_no or h_ref

    return DocumentEnvelope(
        doc_idx=doc_idx,
        doc_id=doc_id,
        title=clean_title,
        doc_type=doc_type or "document",
        date=date,
        status=status or "unspecified",
        source=source,
        sha256=sha256_hex,
        bytes=n_bytes,
        unit_start=unit_start,
        unit_end=unit_end,
        blob_start=blob_start,
        blob_end=blob_end,
        ref_no=ref_no,
        superseded_by=superseded_by,
        source_bank=source_bank,
    )


def detect_obsoleted_rfcs(texts: list[str]) -> set[str]:
    """Scan active RFC headers/texts for 'Obsoletes: <num>' markers."""
    found: set[str] = set()
    for text in texts:
        for m in _OBSOLETES_RE.finditer(text[:2048]):
            for token in re.findall(r"\d{3,5}", m.group(1)):
                found.add(token)
    return found
