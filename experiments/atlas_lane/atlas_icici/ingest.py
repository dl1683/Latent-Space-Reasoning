"""Query-blind ingestion of the full pinned ICICI corpus and precomputed BGE bank.

Builds:
  1. Multi-granularity latent observations (doc head with boilerplate suppression,
     doc body, ~304K 16-unit latent passages, dispersion, continuous temporal coords).
  2. Zero-SGD BGE authority event scores & exact anchor unit pointers.
  3. Directed supersession/withdrawal/edition chains (T_sup), parallel entity-scope
     sibling graph (T_sibling), circular/operational families, and cross-issuer
     regulatory/family bridges (T_bridge).
  4. Cleaned real document titles (fixing 1,243 .PDF filename titles in manifest.jsonl)
     for the separate [S] readout/custody layer.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from datetime import date
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import sys
import time
from typing import Any

import numpy as np

from .schema import (
    AUTH_EVENTS,
    BRIDGE_CIT_REF,
    BRIDGE_FAMILY_LAYER,
    BRIDGE_REG_BASIS,
    DOC_TYPE_TO_ID,
    EDGE_NEWER_EDITION,
    EDGE_REISSUE,
    EDGE_SUPERSEDES_SECTION,
    EDGE_SUPERSEDES_STRONG,
    EMBED_DIM,
    ENC_FULL_ROOT,
    FAMILY_KIND_TO_ID,
    ICICI_CORPUS_ROOT,
    ISSUER_TO_ID,
    SECTION_BLOCK_UNITS,
    STATUS_TO_ID,
    STRATUM_TO_ID,
    map_doc_type,
    map_stratum,
    path_allowed,
    title_allowed,
)

# Generic label-free authority prototypes (zero SGD, matching components/authority/register.py).
AUTH_PROTOTYPES = {
    "withdrawal": [
        "This circular has been withdrawn.",
        "Withdrawn with effect from the date mentioned above.",
        "This notification stands withdrawn and is no longer in force.",
        "The instructions in this document have been withdrawn.",
        "This document is withdrawn.",
    ],
    "supersession": [
        "In supersession of the earlier circular, the following instructions are issued.",
        "This direction supersedes the instructions contained in the circulars listed below.",
        "The circulars listed in the annex are hereby repealed.",
        "This document obsoletes the earlier specification.",
        "The previous guidelines shall cease to be in force.",
    ],
    "edition": [
        "Updated as on the date shown.",
        "This consolidated edition incorporates all amendments issued up to this date.",
        "Master Direction, updated as on",
        "Revised edition replacing the previous version.",
    ],
    "amendment": [
        "Amendment to the Master Direction.",
        "The following paragraph shall be amended as under.",
        "The existing clause is substituted with the following.",
        "Changes from the previous version of this document.",
    ],
    "restoration": [
        "The withdrawn circular is hereby restored.",
        "The earlier instructions are reinstated with immediate effect.",
        "The withdrawal of the circular is rescinded and it is restored to force.",
    ],
}
AUTH_NEUTRAL = [
    "Banks are advised to ensure compliance with these instructions.",
    "The customer shall submit the documents listed below.",
    "The interest rate shall be calculated on a daily basis.",
    "A reference is invited to the circular on the subject.",
    "Please acknowledge receipt.",
]

MONTHS = (
    "january", "february", "march", "april", "may", "june",
    "july", "august", "september", "october", "november", "december",
)
_MON = r"(?:jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec)[a-z]*"
DATE_RE = re.compile(
    rf"\b({_MON})\.?\s+(\d{{1,2}}),?\s+(\d{{4}})\b|"
    rf"\b(\d{{1,2}})(?:st|nd|rd|th)?\s+({_MON})\.?,?\s+(\d{{4}})\b|"
    rf"\b(\d{{4}})-(\d{{2}})-(\d{{2}})\b|"
    rf"\b({_MON})\s+(\d{{4}})\b",
    re.I,
)
UPDATED_RE = re.compile(
    rf"(?:updated|amended|revised|corrected)\s+(?:as\s+on|up\s*to|upto)\s*:?\s*"
    rf"((?:{_MON}\.?\s+\d{{1,2}},?\s+\d{{4}})|(?:\d{{1,2}}(?:st|nd|rd|th)?\s+{_MON}\.?,?\s+\d{{4}}))",
    re.I,
)
WITHDRAWN_TEXT_RE = re.compile(
    r"\bwithdrawn\s+with\s+effect\s+from\b|\bstands\s+withdrawn\b|"
    r"\bhas\s+been\s+withdrawn\b|\bcircular\s+is\s+withdrawn\b",
    re.I,
)
SUPERSEDE_LINE_RE = re.compile(
    r"\bin\s+supersession\s+of\b|\bsupersedes?\s+(?:the\s+)?(?:earlier|existing|above|following|instructions|circular|guidelines|directions)\b|"
    r"\bhereby\s+repealed\b|\blist\s+of\s+circulars\s+(?:repealed|superseded|consolidated)\b",
    re.I,
)
RBI_REF_RE = re.compile(r"\bRBI/(?:[A-Za-z0-9.\-]+/)?\d{4}-\d{2,4}/\d+\b", re.I)
BAD_TITLE_RE = re.compile(r"\.pdf$|^pdf\s+version|^[0-9a-z_]{16,}$", re.I)
RBI_ENTITY_DIR_RE = re.compile(
    r"Reserve\s+Bank\s+of\s+India\s*\(([^()]{3,55}?)\s+[–—-]\s+([^()]{3,110}?)\)\s*Directions,\s*(\d{4})",
    re.I,
)
REG_BASIS_RE = re.compile(r"Regulatory\s+basis\s*\r?\n-+\s*\r?\n(.*)", re.S | re.I)
SR_CODE_RE = re.compile(r"\b(SR-[A-Z]{3})\b")
ENTITY_SCOPE_PATTERNS = (
    ("Commercial Banks", re.compile(r"\b(?:scheduled\s+)?commercial\s+banks?\b", re.I)),
    ("Small Finance Banks", re.compile(r"\bsmall\s+finance\s+banks?\b", re.I)),
    ("Payments Banks", re.compile(r"\bpayments?\s+banks?\b", re.I)),
    ("Local Area Banks", re.compile(r"\blocal\s+area\s+banks?\b", re.I)),
    ("Regional Rural Banks", re.compile(r"\bregional\s+rural\s+banks?\b|\bRRBs?\b")),
    ("Urban Co-operative Banks", re.compile(r"\burban\s+co-?operative\s+banks?\b|\bUCBs?\b", re.I)),
    ("Rural Co-operative Banks", re.compile(r"\brural\s+co-?operative\s+banks?\b|\bStCBs?\b|\bDCCBs?\b", re.I)),
    ("Co-operative Banks", re.compile(r"\bco-?operative\s+banks?\b", re.I)),
    ("NBFCs", re.compile(r"\bnon-?banking\s+financial\s+compan(?:y|ies)\b|\bNBFCs?\b", re.I)),
    ("AIFIs", re.compile(r"\ball\s+india\s+financial\s+institutions?\b|\bAIFIs?\b", re.I)),
    ("Prepaid Payment Instruments", re.compile(r"\bprepaid\s+payment\s+instruments?\b|\bPPIs?\b", re.I)),
)


def sha256_file(path: Path, chunk_bytes: int = 16 * 1024 * 1024) -> str:
    h = sha256()
    with path.open("rb") as f:
        while True:
            buf = f.read(chunk_bytes)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8-sig") as f:
        return [json.loads(line) for line in f if line.strip()]


def parse_dates(text: str) -> list[date]:
    out: list[date] = []
    for m in DATE_RE.finditer(text or ""):
        g = m.groups()
        try:
            if g[0]:
                mon, day, yr = g[0], int(g[1]), int(g[2])
            elif g[3]:
                mon, day, yr = g[4], int(g[3]), int(g[5])
            elif g[6]:
                out.append(date(int(g[6]), int(g[7]), int(g[8])))
                continue
            else:
                mon, day, yr = g[9], 1, int(g[10])
            if not (1930 <= yr <= 2035):
                continue
            mi = next(i for i, name in enumerate(MONTHS) if name.startswith(mon.lower()[:3]))
            out.append(date(yr, mi + 1, day))
        except (ValueError, StopIteration):
            continue
    return out


def date_to_year(d: date | None) -> float:
    if d is None:
        return float("nan")
    return round(d.year + (d.timetuple().tm_yday - 1) / 365.25, 4)


def parse_single_date(text: str) -> date | None:
    ds = parse_dates(text)
    return ds[0] if ds else None


def extract_latest_updated_date(head_text: str) -> date | None:
    ds: list[date] = []
    for m in UPDATED_RE.finditer(head_text):
        ds.extend(parse_dates(m.group(1)))
    return max(ds) if ds else None


def clean_display_title(raw_title: str, doc_type: str, head_text: str, ref_no: str) -> str:
    """Repair filename-only manifest titles (e.g. 169MD.PDF) using the document header text."""
    title = " ".join((raw_title or "").split())
    if title and not BAD_TITLE_RE.search(title) and len(title) >= 8:
        # Still append "(Updated as on ...)" if the manifest title got truncated mid-parenthesis.
        if title.endswith("( Updated as on") or title.endswith("(Updated as on"):
            upd = extract_latest_updated_date(head_text)
            if upd:
                title = f"{title} {upd.isoformat()})"
        return title[:220]

    flat = " ".join(head_text.split())
    # 1. RBI 2025 Directions pattern: "Reserve Bank of India (<Entity> – <Topic>) Directions, 2025 (...)"
    m = re.search(
        r"(Reserve\s+Bank\s+of\s+India\s*\([^()]{3,55}\s+[–—-]\s+[^()]{3,120}\)\s*Directions,\s*\d{4}"
        r"(?:\s*\((?:Updated|Amended)[^)]{0,45}\))?)",
        flat,
        re.I,
    )
    if m:
        return " ".join(m.group(1).split())[:220]

    # 2. RBI Master Direction / Master Circular explicit title line.
    lines = [" ".join(ln.split()) for ln in head_text.splitlines() if ln.strip()]
    for i, ln in enumerate(lines[:35]):
        if re.match(r"^(?:Master\s+(?:Direction|Circular)|RBI\s+Master\s+Direction)\b", ln, re.I):
            cand = ln
            if i + 1 < len(lines) and len(cand) < 95 and not re.match(
                r"^(?:To\b|Madam|Dear|Chapter|Table|Section|\d+\.|RBI/|DOR\.|DBR\.|FED\b|\(Updated)",
                lines[i + 1],
                re.I,
            ):
                if not cand.endswith("."):
                    cand = f"{cand} {lines[i + 1]}"
            return cand[:220]

    # 3. Line immediately after "Madam / Dear Sir" salutation in RBI circulars/MDs.
    for i, ln in enumerate(lines[:30]):
        if re.search(r"\b(?:Madam\s*/\s*(?:Dear\s+)?Sir|Dear\s+Sir\s*/\s*Madam)\b", ln, re.I):
            for j in range(i + 1, min(len(lines), i + 4)):
                cand = lines[j]
                if len(cand) >= 12 and not re.match(r"^(?:Please\s+refer|In\s+terms|With\s+a\s+view|\d+\.)", cand, re.I):
                    if j + 1 < len(lines) and len(cand) < 85 and not cand.endswith(".") and len(lines[j + 1]) < 95:
                        if not re.match(r"^(?:Please\s+refer|In\s+terms|The\s+provisions|\d+\.)", lines[j + 1], re.I):
                            cand = f"{cand} {lines[j + 1]}"
                    return cand[:220]
            break

    # 4. General header line selection (skip filename, mastheads, bare refs/dates/numbers/URLs).
    skip_re = re.compile(
        r"\.pdf$|^https?://|^www\.|^RBI/|^[A-Z]{2,5}\.[A-Z]|^RESERVE\s+BANK\s+OF\s+INDIA|"
        r"^ARTICLE$|^TABLE\s+OF\s+CONTENTS|^[\d\s\-–—./()]+$|^\(?Updated\s+as\s+on|"
        r"^All\s+(?:Scheduled|Authorised|Banks|NBFC)|^The\s+Chairman|^Chief\s+Executive|"
        r"^भारतीय|^To,?$|^Madam|^Dear\s+Sir|^SYNTHETIC\s+DEMO|^=+$|^-+$|"
        r"^RBI\s+Bulletin\s+[A-Za-z]+\s+\d{4}$",
        re.I,
    )
    for i, ln in enumerate(lines[:20]):
        if len(ln) < 10 or len(ln) > 190:
            continue
        if skip_re.search(ln):
            continue
        # Skip bare dates.
        if parse_single_date(ln) and len(ln) <= 24:
            continue
        cand = ln.rstrip("*").strip()
        if i + 1 < len(lines) and len(cand) < 60 and not skip_re.search(lines[i + 1]) and len(lines[i + 1]) < 90:
            nxt = lines[i + 1].rstrip("*").strip()
            if nxt.lower() != cand.lower() and not nxt.endswith("."):
                cand = f"{cand} — {nxt}"
        return cand[:220]

    # 5. Fallback: clean filename stem.
    stem = re.sub(r"\.pdf$", "", title, flags=re.I)
    stem = re.sub(r"[_]+", " ", stem).strip()
    return (stem or ref_no or "Untitled document")[:220]


def detect_entity_scope(title: str, head_text: str) -> tuple[str, str, str]:
    """Return (entity_scope, normalized_topic_key, year_str) for parallel-scope detection."""
    m = RBI_ENTITY_DIR_RE.search(title)
    if not m:
        m = RBI_ENTITY_DIR_RE.search(" ".join(head_text[:1200].split()))
    if m:
        ent = " ".join(m.group(1).split())
        topic = " ".join(m.group(2).split()).lower()
        yr = m.group(3)
        return ent, topic, yr
    # Check standard entity scope mentions in title alone (high precision).
    for label, pat in ENTITY_SCOPE_PATTERNS:
        if pat.search(title):
            return label, "", ""
    return "", "", ""


def extract_regulatory_basis(text: str) -> list[str]:
    m = REG_BASIS_RE.search(text[-3500:])
    if not m:
        return []
    out: list[str] = []
    for line in m.group(1).splitlines():
        if "|" not in line or "Instrument" in line:
            continue
        if re.match(r"^\s*\|[\s\-|]+\|\s*$", line):
            continue
        cols = [c.strip() for c in line.strip().strip("|").split("|")]
        if cols and len(cols[0]) >= 6:
            out.append(cols[0])
    return out


BGE_SNAPSHOT_DEFAULT = (
    Path.home()
    / ".cache/huggingface/hub/models--BAAI--bge-small-en-v1.5/snapshots/5c38ec7c405ec4b44b94cc5a9bb96e735b38267a"
)
BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
BGE_DOC_PREFIX = ""
BGE_MAX_LENGTH = 256


class BGEQueryEncoder:
    """Zero-torch, pure-NumPy BAAI/bge-small-en-v1.5 encoder (0.99993 cosine parity with GPU fp16).

    Loads pinned safetensors + tokenizers directly in ~0.3-1.4s with zero PyTorch/CUDA import
    overhead and runs cleanly on CPU without GPU queue contention.
    """

    def __init__(self, snapshot_dir: Path | None = None, *, max_length: int = BGE_MAX_LENGTH):
        from safetensors.numpy import load_file
        from scipy.special import erf
        from tokenizers import Tokenizer

        self._erf = erf
        snap = Path(snapshot_dir) if snapshot_dir is not None else BGE_SNAPSHOT_DEFAULT
        if not (snap / "model.safetensors").is_file():
            raise FileNotFoundError(f"Pinned BGE snapshot not found at {snap}")
        self.model_path = snap
        self.settings = {
            "repo": "BAAI/bge-small-en-v1.5",
            "revision": "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a",
            "query_prefix": BGE_QUERY_PREFIX,
            "doc_prefix": BGE_DOC_PREFIX,
            "max_length": max_length,
            "pooling": "cls",
            "normalization": "l2_fp32",
        }
        raw_w = load_file(str(snap / "model.safetensors"))
        w: dict[str, np.ndarray] = {}
        for k, v in raw_w.items():
            if k.endswith(".weight") and v.ndim == 2 and not k.startswith("embeddings."):
                w[k + ".T"] = np.ascontiguousarray(v.T, dtype=np.float32)
            elif v.dtype == np.int64:
                w[k] = v
            else:
                w[k] = np.ascontiguousarray(v, dtype=np.float32)
        self._w = w
        self._tok = Tokenizer.from_file(str(snap / "tokenizer.json"))
        self._tok.enable_truncation(max_length=max_length)
        self._tok.enable_padding(pad_id=0, pad_token="[PAD]")
        self.cache: dict[str, np.ndarray] = {}

    @staticmethod
    def _layernorm(x: np.ndarray, gamma: np.ndarray, beta: np.ndarray) -> np.ndarray:
        m = x.mean(axis=-1, keepdims=True)
        v = ((x - m) ** 2).mean(axis=-1, keepdims=True)
        return (x - m) / np.sqrt(v + 1e-12) * gamma + beta

    def _forward_batch(self, texts: list[str]) -> np.ndarray:
        w = self._w
        encs = self._tok.encode_batch(texts)
        ids = np.asarray([e.ids for e in encs], dtype=np.int64)
        tt = np.asarray([e.type_ids for e in encs], dtype=np.int64)
        mask = np.asarray([e.attention_mask for e in encs], dtype=np.float32)
        B, L = ids.shape
        pos = np.arange(L, dtype=np.int64)[None, :]
        x = (
            w["embeddings.word_embeddings.weight"][ids]
            + w["embeddings.position_embeddings.weight"][pos]
            + w["embeddings.token_type_embeddings.weight"][tt]
        )
        x = self._layernorm(x, w["embeddings.LayerNorm.weight"], w["embeddings.LayerNorm.bias"])
        attn_bias = (1.0 - mask)[:, None, None, :] * (-1e9)
        inv_sqrt = 0.17677669529663687  # 1 / sqrt(32)
        erf_fn = self._erf
        for i in range(12):
            p = f"encoder.layer.{i}."
            q = (x @ w[p + "attention.self.query.weight.T"] + w[p + "attention.self.query.bias"]).reshape(B, L, 12, 32).transpose(0, 2, 1, 3)
            k = (x @ w[p + "attention.self.key.weight.T"] + w[p + "attention.self.key.bias"]).reshape(B, L, 12, 32).transpose(0, 2, 1, 3)
            v = (x @ w[p + "attention.self.value.weight.T"] + w[p + "attention.self.value.bias"]).reshape(B, L, 12, 32).transpose(0, 2, 1, 3)
            sc = np.matmul(q, k.transpose(0, 1, 3, 2)) * inv_sqrt + attn_bias
            sc -= sc.max(axis=-1, keepdims=True)
            probs = np.exp(sc)
            probs /= probs.sum(axis=-1, keepdims=True)
            ctx = np.matmul(probs, v).transpose(0, 2, 1, 3).reshape(B, L, 384)
            ao = ctx @ w[p + "attention.output.dense.weight.T"] + w[p + "attention.output.dense.bias"]
            x = self._layernorm(x + ao, w[p + "attention.output.LayerNorm.weight"], w[p + "attention.output.LayerNorm.bias"])
            inter = x @ w[p + "intermediate.dense.weight.T"] + w[p + "intermediate.dense.bias"]
            inter = 0.5 * inter * (1.0 + erf_fn(inter * 0.7071067811865475))
            out = inter @ w[p + "output.dense.weight.T"] + w[p + "output.dense.bias"]
            x = self._layernorm(x + out, w[p + "output.LayerNorm.weight"], w[p + "output.LayerNorm.bias"])
        cls = x[:, 0, :]
        norms = np.linalg.norm(cls, axis=-1, keepdims=True)
        return (cls / np.maximum(norms, 1e-12)).astype(np.float32)

    def encode_queries(self, texts: list[str], *, use_query_prefix: bool = True, batch_size: int = 32) -> np.ndarray:
        prefix = self.settings["query_prefix"] if use_query_prefix else self.settings["doc_prefix"]
        out: list[np.ndarray] = []
        uncached_idx: list[int] = []
        uncached_txt: list[str] = []
        for idx, t in enumerate(texts):
            key = f"{int(use_query_prefix)}:{t}"
            if key in self.cache:
                out.append(self.cache[key])
            else:
                out.append(np.empty(0, dtype=np.float32))
                uncached_idx.append(idx)
                uncached_txt.append(prefix + t)
        if uncached_txt:
            for start in range(0, len(uncached_txt), batch_size):
                batch_txt = uncached_txt[start : start + batch_size]
                vecs = self._forward_batch(batch_txt)
                for j, vec in enumerate(vecs):
                    orig_idx = uncached_idx[start + j]
                    key = f"{int(use_query_prefix)}:{texts[orig_idx]}"
                    self.cache[key] = vec
                    out[orig_idx] = vec
        return np.stack(out, axis=0) if out else np.zeros((0, EMBED_DIM), dtype=np.float32)

    def encode_query(self, text: str) -> np.ndarray:
        return self.encode_queries([text], use_query_prefix=True)[0]


def compute_proto_authority_directions(encoder: BGEQueryEncoder) -> np.ndarray:
    """Zero-SGD label-free authority event directions in BGE-small 384-d space."""
    neu = encoder.encode_queries(AUTH_NEUTRAL, use_query_prefix=False).mean(axis=0)
    dirs = []
    for ev in AUTH_EVENTS:
        pos = encoder.encode_queries(AUTH_PROTOTYPES[ev], use_query_prefix=False).mean(axis=0)
        d = pos - neu
        d = d / max(float(np.linalg.norm(d)), 1e-12)
        dirs.append(d.astype(np.float32))
    return np.stack(dirs, axis=0)


def _l2_normalize_rows(x: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    return x / np.maximum(norms, 1e-12)


def _detect_boilerplate_prototypes(
    vecs: np.ndarray,
    admissible_docs: list[dict[str, Any]],
) -> np.ndarray:
    """Find corpus-ubiquitous opening-unit boilerplate vectors purely in latent space.

    Any opening unit (within the first 5 units of a doc) whose cluster has >= 80
    near-identical occurrences (cos >= 0.97) across distinct documents is treated
    as boilerplate (e.g., MCB's 4-line synthetic banner or RBI mastheads).
    """
    sample_vecs = []
    for d in admissible_docs:
        lo = d["unit_start"]
        hi = min(d["unit_end"], lo + 5)
        if hi > lo:
            sample_vecs.append(np.asarray(vecs[lo:hi], dtype=np.float32))
    if not sample_vecs:
        return np.zeros((0, EMBED_DIM), dtype=np.float32)
    X = np.concatenate(sample_vecs, axis=0)
    # Round to coarse quantized hash buckets to find dense exact/near-duplicate modes in O(N).
    rng = np.random.default_rng(20261201)
    proj = rng.standard_normal((EMBED_DIM, 24)).astype(np.float32)
    bits = (X @ proj) > 0
    weights = (1 << np.arange(24, dtype=np.uint32))
    codes = (bits.astype(np.uint32) * weights).sum(axis=1)
    counts = Counter(codes.tolist())
    protos = []
    for code, cnt in counts.most_common(40):
        if cnt < 80:
            break
        mask = codes == code
        cand = X[mask].mean(axis=0)
        cand = cand / max(float(np.linalg.norm(cand)), 1e-12)
        # Verify true cosine >= 0.97 on >= 80 rows.
        if int((X[mask] @ cand >= 0.97).sum()) >= 80:
            if not protos or max(float(cand @ p) for p in protos) < 0.96:
                protos.append(cand.astype(np.float32))
        if len(protos) >= 16:
            break
    return np.stack(protos, axis=0) if protos else np.zeros((0, EMBED_DIM), dtype=np.float32)


def verify_upstream_pins(enc_root: Path, corpus_root: Path, *, verify_vectors_sha: bool = True) -> dict[str, Any]:
    """Verify pinned precomputed BGE bank and corpus metadata before ingestion."""
    enc_meta = json.loads((enc_root / "meta.json").read_text(encoding="utf-8-sig"))
    bge_meta = json.loads((enc_root / "bge_isolated" / "meta.json").read_text(encoding="utf-8-sig"))
    if (
        bge_meta.get("status") != "complete"
        or bge_meta.get("roster_sha256") != enc_meta.get("roster_sha256")
        or bge_meta.get("docs_bin_sha256") != enc_meta.get("docs_bin_sha256")
    ):
        raise ValueError("Precomputed ICICI BGE bank is incomplete or pin-mismatched")
    checks = {
        "docs_jsonl": (enc_root / "docs.jsonl", enc_meta["docs_jsonl_sha256"]),
        "unit_index": (enc_root / "unit_index.npz", enc_meta["unit_index_sha256"]),
        "docs_bin": (enc_root / "docs.bin", enc_meta["docs_bin_sha256"]),
    }
    if verify_vectors_sha:
        checks["bge_vectors"] = (enc_root / "bge_isolated" / "vectors.npy", bge_meta["array_sha256"])
    verified = {}
    for key, (path, expected) in checks.items():
        actual = sha256_file(path)
        if actual != expected:
            raise ValueError(f"Upstream pin mismatch for {key}: {path} ({actual} != {expected})")
        verified[key] = actual
    verified["manifest_jsonl"] = sha256_file(corpus_root / "manifest.jsonl")
    verified["supersession_jsonl"] = sha256_file(corpus_root / "supersession.jsonl")
    verified["roster_sha256"] = enc_meta["roster_sha256"]
    verified["bge_vectors_expected"] = bge_meta["array_sha256"]
    verified["bge_settings"] = bge_meta["settings"]
    return verified


def _build_csr(n_rows: int, edges: list[tuple[int, int, float, int]]) -> dict[str, np.ndarray]:
    """Pack directed weighted typed edges (src, dst, weight, kind) into CSR arrays."""
    by_src: list[list[tuple[int, float, int]]] = [[] for _ in range(n_rows)]
    for s, d, w, k in edges:
        if 0 <= s < n_rows and 0 <= d < n_rows and s != d:
            by_src[s].append((d, w, k))
    indptr = np.zeros(n_rows + 1, dtype=np.int32)
    indices_l: list[int] = []
    weights_l: list[float] = []
    kinds_l: list[int] = []
    for s in range(n_rows):
        # Deduplicate dst per src, keeping max weight / highest-priority kind.
        best: dict[int, tuple[float, int]] = {}
        for d, w, k in by_src[s]:
            prev = best.get(d)
            if prev is None or w > prev[0] or (w == prev[0] and k < prev[1]):
                best[d] = (w, k)
        for d in sorted(best):
            w, k = best[d]
            indices_l.append(d)
            weights_l.append(w)
            kinds_l.append(k)
        indptr[s + 1] = len(indices_l)
    return {
        "indptr": indptr,
        "indices": np.asarray(indices_l, dtype=np.int32),
        "weights": np.asarray(weights_l, dtype=np.float32),
        "kinds": np.asarray(kinds_l, dtype=np.int8),
    }


def ingest_icici(
    corpus_root: Path = ICICI_CORPUS_ROOT,
    enc_root: Path = ENC_FULL_ROOT,
    *,
    encoder: BGEQueryEncoder | None = None,
    verify_vectors_sha: bool = True,
) -> dict[str, Any]:
    """Run full query-blind ingestion over all admissible ICICI docs and BGE unit vectors."""
    t0 = time.perf_counter()
    print("[ingest 1/5] Verifying upstream pins...", flush=True)
    pins = verify_upstream_pins(enc_root, corpus_root, verify_vectors_sha=verify_vectors_sha)
    t_pin = time.perf_counter() - t0
    print(f"[ingest 1/5] Pins verified in {t_pin:.1f}s", flush=True)

    enc_docs = load_jsonl(enc_root / "docs.jsonl")
    manifest_rows = {r["doc_id"]: r for r in load_jsonl(corpus_root / "manifest.jsonl")}
    sup_rows = {r["doc_id"]: r for r in load_jsonl(corpus_root / "supersession.jsonl")}

    # Admissible document filter (identical to tasks/icici/tasks.py and e2e0/live_icici.py).
    admissible_docs: list[dict[str, Any]] = []
    excluded_docs: list[str] = []
    for d in enc_docs:
        doc_id = d["doc_id"]
        m = manifest_rows.get(doc_id)
        if not m or not m.get("text_path"):
            excluded_docs.append(doc_id)
            continue
        if not path_allowed(corpus_root / m["text_path"]) or not title_allowed(m.get("title", "")):
            excluded_docs.append(doc_id)
            continue
        admissible_docs.append(d)

    n_docs = len(admissible_docs)
    doc_id_to_idx = {d["doc_id"]: i for i, d in enumerate(admissible_docs)}

    if encoder is None:
        encoder = BGEQueryEncoder()
    W_auth = compute_proto_authority_directions(encoder)

    # Open memory-mapped pinned source bytes, unit index, and BGE vectors.
    blob = np.memmap(enc_root / "docs.bin", dtype=np.uint8, mode="r")
    with np.load(enc_root / "unit_index.npz", allow_pickle=False) as ui:
        u_start_byte = ui["start_byte"]
        u_end_byte = ui["end_byte"]
    vecs = np.load(enc_root / "bge_isolated" / "vectors.npy", mmap_mode="r", allow_pickle=False)

    t_pool_start = time.perf_counter()
    print(f"[ingest 2/5] Pooling {n_docs:,} admissible docs (excluded {len(excluded_docs)})...", flush=True)
    boilerplate_protos = _detect_boilerplate_prototypes(vecs, admissible_docs)
    print(f"[ingest 2/5] Detected {len(boilerplate_protos)} latent boilerplate prototypes in {time.perf_counter()-t_pool_start:.1f}s", flush=True)

    # Pre-allocate document-level latent arrays.
    Z_doc_head = np.zeros((n_docs, EMBED_DIM), dtype=np.float32)
    Z_doc_body = np.zeros((n_docs, EMBED_DIM), dtype=np.float32)
    doc_disp = np.zeros(n_docs, dtype=np.float16)
    doc_year = np.full(n_docs, np.nan, dtype=np.float32)
    doc_eff_year = np.full(n_docs, np.nan, dtype=np.float32)
    doc_issuer_id = np.zeros(n_docs, dtype=np.int8)
    doc_type_id = np.zeros(n_docs, dtype=np.int8)
    doc_stratum_id = np.zeros(n_docs, dtype=np.int8)
    doc_unit_start = np.zeros(n_docs, dtype=np.int32)
    doc_unit_end = np.zeros(n_docs, dtype=np.int32)
    doc_auth_scores = np.zeros((n_docs, len(AUTH_EVENTS)), dtype=np.float32)
    # Exact anchor unit indices for [withdrawal, supersession, edition] (-1 if none).
    doc_auth_anchors = np.full((n_docs, 3), -1, dtype=np.int32)
    # Bitflags: bit0=latent_withdrawn, bit1=text_withdrawn, bit2=manifest_withdrawn, bit3=manifest_superseded
    doc_auth_flags = np.zeros(n_docs, dtype=np.uint8)

    # Pre-count sections for contiguous allocation.
    sec_counts = [max(1, (d["unit_end"] - d["unit_start"] + SECTION_BLOCK_UNITS - 1) // SECTION_BLOCK_UNITS) for d in admissible_docs]
    n_secs = sum(sec_counts)
    Z_sec = np.zeros((n_secs, EMBED_DIM), dtype=np.float16)
    sec_doc = np.zeros(n_secs, dtype=np.int32)
    sec_u_start = np.zeros(n_secs, dtype=np.int32)
    sec_u_end = np.zeros(n_secs, dtype=np.int32)
    sec_byte_start = np.zeros(n_secs, dtype=np.int32)
    sec_byte_end = np.zeros(n_secs, dtype=np.int32)

    # Metadata records for [S] custody/readout and ingestion-time structure extraction.
    meta_records: list[dict[str, Any]] = []
    entity_topic_groups: dict[tuple[str, str], list[tuple[int, str]]] = defaultdict(list)
    ref_no_groups: dict[str, list[int]] = defaultdict(list)
    mcb_sr_families: dict[str, list[int]] = defaultdict(list)
    mcb_ref_families: dict[str, list[int]] = defaultdict(list)
    mcb_aml_docs: list[int] = []
    reg_basis_by_doc: dict[int, list[str]] = {}
    all_reg_phrases: set[str] = set()
    explicit_sup_text_refs: list[tuple[int, int, str]] = []  # (killer_idx, anchor_unit, ref_no_upper)
    explicit_cit_refs: list[tuple[int, str]] = []

    sec_cursor = 0
    total_eligible_units = 0
    for idx, d in enumerate(admissible_docs):
        doc_id = d["doc_id"]
        m = manifest_rows[doc_id]
        lo, hi = int(d["unit_start"]), int(d["unit_end"])
        n_u = hi - lo
        total_eligible_units += n_u
        doc_unit_start[idx] = lo
        doc_unit_end[idx] = hi

        src = (m.get("source") or "other").strip().lower()
        col = (m.get("collection") or "other").strip().lower()
        dtype = map_doc_type(src, col)
        stratum = map_stratum(dtype)
        doc_issuer_id[idx] = ISSUER_TO_ID.get(src, ISSUER_TO_ID["other"])
        doc_type_id[idx] = DOC_TYPE_TO_ID.get(dtype, DOC_TYPE_TO_ID["other"])
        doc_stratum_id[idx] = STRATUM_TO_ID[stratum]

        # Read header & tail text slices from pinned docs.bin for title repair, dates, chains.
        b_lo, b_hi = int(d["blob_start"]), int(d["blob_end"])
        head_len = min(b_hi - b_lo, 2600)
        head_text = blob[b_lo : b_lo + head_len].tobytes().decode("utf-8", errors="replace")
        ref_no = (m.get("ref_no") or "").strip()
        cleaned_title = clean_display_title(m.get("title", ""), dtype, head_text, ref_no)

        orig_date = parse_single_date(m.get("doc_date", ""))
        upd_date = extract_latest_updated_date(head_text)
        eff_date = max([x for x in (orig_date, upd_date) if x is not None], default=None)
        doc_year[idx] = date_to_year(orig_date)
        doc_eff_year[idx] = date_to_year(eff_date)

        # Latent pooling from pinned BGE vectors.
        V = np.asarray(vecs[lo:hi], dtype=np.float32)
        body_vec = V.mean(axis=0)
        body_vec /= max(float(np.linalg.norm(body_vec)), 1e-12)
        Z_doc_body[idx] = body_vec
        doc_disp[idx] = np.float16(max(0.0, 1.0 - float((V @ body_vec).mean())))

        # Boilerplate-suppressed head vector (purely latent filtering).
        head_n = min(16, n_u)
        V_head = V[:head_n]
        if len(boilerplate_protos):
            bp_sim = (V_head @ boilerplate_protos.T).max(axis=1)
            keep = np.flatnonzero(bp_sim <= 0.96)
            if len(keep) < 2:
                keep = np.arange(min(8, head_n))
            else:
                keep = keep[:8]
        else:
            keep = np.arange(min(8, head_n))
        head_vec = V_head[keep].mean(axis=0)
        head_vec /= max(float(np.linalg.norm(head_vec)), 1e-12)
        Z_doc_head[idx] = head_vec

        # Zero-SGD latent authority scoring over opening units (first 20 units).
        auth_n = min(20, n_u)
        S_head = V[:auth_n] @ W_auth.T
        doc_auth_scores[idx] = S_head.max(axis=0)
        w_best = int(S_head[:, 0].argmax())
        s_best = int(S_head[:, 1].argmax())
        e_best = int(S_head[:, 2].argmax())
        if S_head[w_best, 0] >= 0.22:
            doc_auth_anchors[idx, 0] = lo + w_best
            doc_auth_flags[idx] |= 1  # latent_withdrawn
        if S_head[s_best, 1] >= 0.22:
            doc_auth_anchors[idx, 1] = lo + s_best
        if S_head[e_best, 2] >= 0.10:
            doc_auth_anchors[idx, 2] = lo + e_best

        # Verify/refine withdrawal anchor from header text as well.
        man_status = (m.get("status") or "active").strip().lower()
        if man_status == "withdrawn":
            doc_auth_flags[idx] |= 4
        elif man_status == "superseded":
            doc_auth_flags[idx] |= 8
        m_w = WITHDRAWN_TEXT_RE.search(head_text[:1500])
        if m_w:
            doc_auth_flags[idx] |= 2
            # Locate the exact unit covering this withdrawal byte offset.
            byte_pos = len(head_text[: m_w.start()].encode("utf-8"))
            u_slice_e = u_end_byte[lo : lo + min(24, n_u)]
            pos_rel = int(np.searchsorted(u_slice_e, byte_pos, side="right"))
            doc_auth_anchors[idx, 0] = lo + min(pos_rel, min(24, n_u) - 1)

        # Passage/section pooling (16-unit blocks).
        for b_off in range(0, n_u, SECTION_BLOCK_UNITS):
            b_end = min(n_u, b_off + SECTION_BLOCK_UNITS)
            sv = V[b_off:b_end].mean(axis=0)
            sv /= max(float(np.linalg.norm(sv)), 1e-12)
            Z_sec[sec_cursor] = sv.astype(np.float16)
            sec_doc[sec_cursor] = idx
            sec_u_start[sec_cursor] = lo + b_off
            sec_u_end[sec_cursor] = lo + b_end
            sec_byte_start[sec_cursor] = int(u_start_byte[lo + b_off])
            sec_byte_end[sec_cursor] = int(u_end_byte[lo + b_end - 1])
            sec_cursor += 1

        # Structural metadata extraction for circular families, entity siblings, and bridges.
        ent_scope, ent_topic, ent_yr = detect_entity_scope(cleaned_title, head_text)
        if ent_scope and ent_topic and ent_yr:
            entity_topic_groups[(ent_topic, ent_yr)].append((idx, ent_scope))
        if ref_no and src == "rbi":
            ref_no_groups[ref_no.upper()].append(idx)

        # MCB internal families & regulatory basis citations.
        mcb_fam_code = ""
        if src == "internal":
            if dtype == "int_aml_advisory":
                mcb_aml_docs.append(idx)
                mcb_fam_code = "MCB-AML-ADV"
            elif dtype == "int_reference":
                ref_parts = ref_no.split("/")
                rkey = ref_parts[2] if len(ref_parts) >= 3 else "REF"
                mcb_ref_families[rkey].append(idx)
                mcb_fam_code = f"MCB-REF-{rkey}"
            else:
                m_sr = SR_CODE_RE.search(ref_no) or SR_CODE_RE.search(doc_id.upper())
                if m_sr:
                    code = m_sr.group(1)
                    mcb_sr_families[code].append(idx)
                    mcb_fam_code = f"MCB-{code}"
            tail_len = min(b_hi - b_lo, 3500)
            tail_text = blob[b_hi - tail_len : b_hi].tobytes().decode("utf-8", errors="replace")
            phrases = extract_regulatory_basis(tail_text)
            if phrases:
                reg_basis_by_doc[idx] = phrases
                all_reg_phrases.update(phrases)
        elif src == "rbi":
            # Scan opening text for explicit supersession or reference citations to other RBI circulars.
            own_ref = ref_no.upper()
            if SUPERSEDE_LINE_RE.search(head_text):
                for rmatch in RBI_REF_RE.finditer(head_text):
                    cited = rmatch.group(0).upper()
                    if cited != own_ref:
                        explicit_sup_text_refs.append((idx, doc_auth_anchors[idx, 1] if doc_auth_anchors[idx, 1] >= 0 else lo, cited))
            else:
                seen_refs = set()
                for rmatch in RBI_REF_RE.finditer(head_text):
                    cited = rmatch.group(0).upper()
                    if cited != own_ref and cited not in seen_refs:
                        seen_refs.add(cited)
                        explicit_cit_refs.append((idx, cited))
                        if len(seen_refs) >= 6:
                            break

        meta_records.append(
            {
                "doc_idx": idx,
                "enc_doc_idx": int(d["doc_idx"]),
                "doc_id": doc_id,
                "title": cleaned_title,
                "raw_title": " ".join((m.get("title") or "").split()),
                "source": src,
                "collection": col,
                "doc_type": dtype,
                "stratum": stratum,
                "ref_no": ref_no,
                "doc_date": orig_date.isoformat() if orig_date else (m.get("doc_date") or "").strip(),
                "updated_date": upd_date.isoformat() if upd_date else "",
                "eff_date": eff_date.isoformat() if eff_date else "",
                "manifest_status": man_status,
                "entity_scope": ent_scope,
                "mcb_fam_code": mcb_fam_code,
                "topics": list(m.get("topics") or []),
                "blob_start": b_lo,
                "blob_end": b_hi,
                "bytes": int(d["bytes"]),
                "sha256": d["sha256"],
                "unit_start": lo,
                "unit_end": hi,
            }
        )

    assert sec_cursor == n_secs
    t_pool = time.perf_counter() - t_pool_start
    print(f"[ingest 3/5] Pooled {n_docs:,} docs / {n_secs:,} sections / {total_eligible_units:,} units in {t_pool:.1f}s", flush=True)

    t_graph_start = time.perf_counter()
    # Match Branch Circulars (which don't have SR-XXX in ref_no) to MCB procedure families via latent body cosine!
    sr_codes = sorted(mcb_sr_families)
    if sr_codes:
        sr_centroids = np.stack(
            [_l2_normalize_rows(Z_doc_body[mcb_sr_families[c]].mean(axis=0, keepdims=True))[0] for c in sr_codes],
            axis=0,
        )
        for idx, rec in enumerate(meta_records):
            if rec["doc_type"] == "int_branch_circular" and not rec["mcb_fam_code"]:
                sims = sr_centroids @ Z_doc_body[idx]
                best_k = int(sims.argmax())
                if sims[best_k] >= 0.72:
                    code = sr_codes[best_k]
                    mcb_sr_families[code].append(idx)
                    rec["mcb_fam_code"] = f"MCB-{code}"

    # ---------------- Build Directed Supersession & Edition Graph (T_sup: victim -> killer)
    sup_edges: list[tuple[int, int, float, int]] = []
    # 1. From supersession.jsonl
    for doc_id, srow in sup_rows.items():
        v_idx = doc_id_to_idx.get(doc_id)
        if v_idx is None:
            continue
        dstat = (srow.get("derived_status") or "").strip().lower()
        conf = (srow.get("confidence") or "").strip().lower()
        if dstat == "superseded" or conf == "strong":
            ekind, ew = EDGE_SUPERSEDES_STRONG, 1.0
        elif dstat == "possibly_superseded" or conf == "section":
            ekind, ew = EDGE_SUPERSEDES_SECTION, 0.75
        else:
            ekind, ew = EDGE_REISSUE, 0.85
        for killer_id in set(srow.get("superseded_by") or []):
            k_idx = doc_id_to_idx.get(killer_id)
            if k_idx is not None and k_idx != v_idx:
                sup_edges.append((v_idx, k_idx, ew, ekind))

    # 2. Same RBI ref_no strict-later edition chains (never mark equal-date duplicates as superseded!).
    edition_families: list[tuple[int, list[int]]] = []
    for ref_key, members in ref_no_groups.items():
        if len(members) < 2:
            continue
        dated = [(i, doc_eff_year[i]) for i in members if np.isfinite(doc_eff_year[i])]
        if len(dated) >= 2:
            dated.sort(key=lambda x: (x[1], x[0]))
            max_yr = dated[-1][1]
            # Only create newer-edition edges if there are strictly distinct dates (> 0.02 yr apart).
            latest_members = [i for i, yr in dated if max_yr - yr <= 0.02]
            older_members = [i for i, yr in dated if max_yr - yr > 0.02]
            if older_members and latest_members:
                edition_families.append((FAMILY_KIND_TO_ID["rbi_edition_chain"], [i for i, _ in dated]))
                for ov in older_members:
                    for lv in latest_members:
                        sup_edges.append((ov, lv, 0.95, EDGE_NEWER_EDITION))

    # 3. Explicit text supersession ref_no links (when ref_no uniquely/cleanly identifies an older circular).
    for k_idx, _anchor_u, cited_ref in explicit_sup_text_refs:
        victims = ref_no_groups.get(cited_ref, [])
        if 1 <= len(victims) <= 3:
            k_yr = doc_eff_year[k_idx]
            for v_idx in victims:
                v_yr = doc_eff_year[v_idx]
                if v_idx != k_idx and (not np.isfinite(k_yr) or not np.isfinite(v_yr) or k_yr >= v_yr - 0.01):
                    sup_edges.append((v_idx, k_idx, 0.90, EDGE_SUPERSEDES_STRONG))

    T_sup = _build_csr(n_docs, sup_edges)

    # ---------------- Canonical Authority Status Resolution (computed strictly from flags + T_sup)
    # Follows peer lifecycle rules: withdrawal abstains; superseded never reinstated.
    doc_status_id = np.full(n_docs, STATUS_TO_ID["active"], dtype=np.int8)
    for idx in range(n_docs):
        flags = int(doc_auth_flags[idx])
        s_lo, s_hi = int(T_sup["indptr"][idx]), int(T_sup["indptr"][idx + 1])
        in_kinds = set(T_sup["kinds"][s_lo:s_hi].tolist()) if s_hi > s_lo else set()
        if (flags & 4) or (flags & 2) or (flags & 1):
            # Manifest withdrawn OR explicit header withdrawal text OR strong latent withdrawal prototype.
            # Require latent-only withdrawal without text/manifest confirmation to be very sharp (>= 0.27)
            # to avoid false demotions on "cash withdrawal" circulars!
            if (flags & 4) or (flags & 2) or (doc_auth_scores[idx, 0] >= 0.27):
                doc_status_id[idx] = STATUS_TO_ID["withdrawn"]
                continue
        if (flags & 8) or (EDGE_SUPERSEDES_STRONG in in_kinds):
            doc_status_id[idx] = STATUS_TO_ID["superseded"]
        elif EDGE_NEWER_EDITION in in_kinds:
            doc_status_id[idx] = STATUS_TO_ID["older_edition"]
        elif EDGE_REISSUE in in_kinds:
            doc_status_id[idx] = STATUS_TO_ID["likely_superseded_reissue"]
        elif EDGE_SUPERSEDES_SECTION in in_kinds:
            doc_status_id[idx] = STATUS_TO_ID["possibly_superseded"]

    # ---------------- Parallel Entity-Scope Sibling Graph (T_sibling)
    sibling_edges: list[tuple[int, int, float, int]] = []
    sibling_families: list[tuple[int, list[int]]] = []
    # 1. Explicit RBI (<Entity> – <Topic>) Directions, YYYY multi-entity families.
    for (topic, yr), pairs in sorted(entity_topic_groups.items()):
        distinct_ents = {ent for _, ent in pairs}
        if len(distinct_ents) < 2:
            continue
        idxs = sorted({i for i, _ in pairs})
        sibling_families.append((FAMILY_KIND_TO_ID["rbi_entity_siblings"], idxs))
        for a in idxs:
            for b in idxs:
                if a != b and meta_records[a]["entity_scope"] != meta_records[b]["entity_scope"]:
                    sibling_edges.append((a, b, 1.0, 1))

    # 2. Latent head-similarity cross-entity siblings among active RBI circulars/directions
    #    (catches e.g. Limiting Liability 11040 Commercial Banks vs 11188 Co-op Banks vs 11446 PPI!).
    scoped_rbi = [
        i for i in range(n_docs)
        if meta_records[i]["source"] == "rbi"
        and meta_records[i]["entity_scope"]
        and doc_status_id[i] == STATUS_TO_ID["active"]
    ]
    if len(scoped_rbi) >= 2:
        H_sc = Z_doc_head[scoped_rbi]
        for start in range(0, len(scoped_rbi), 512):
            blk = H_sc[start : start + 512] @ H_sc.T
            ii, jj = np.nonzero(blk >= 0.90)
            for a_rel, b_rel in zip(ii.tolist(), jj.tolist()):
                a_pos = start + a_rel
                if a_pos >= b_rel:
                    continue
                ia, ib = scoped_rbi[a_pos], scoped_rbi[b_rel]
                if meta_records[ia]["entity_scope"] != meta_records[ib]["entity_scope"]:
                    sim = float(blk[a_rel, b_rel])
                    sibling_edges.append((ia, ib, sim, 2))
                    sibling_edges.append((ib, ia, sim, 2))

    # Also link the 2016 KYC MD active edition (`RBI/DBR/2015-16/18` latest) with the 2025 Commercial Banks KYC MD
    # via latent head similarity when both are active MDs with high body/head cosine (>= 0.85) so maps show both!
    active_mds = [
        i for i in range(n_docs)
        if meta_records[i]["doc_type"] == "rbi_master_direction"
        or (meta_records[i]["source"] == "rbi" and "master direction" in meta_records[i]["title"].lower())
    ]
    active_mds = [i for i in active_mds if doc_status_id[i] == STATUS_TO_ID["active"]]
    if len(active_mds) >= 2:
        H_md = Z_doc_body[active_mds]
        S_md = H_md @ H_md.T
        np.fill_diagonal(S_md, -1.0)
        for a_pos, ia in enumerate(active_mds):
            # Connect top-2 active MDs with very high body cosine >= 0.88 and distinct ref_nos.
            row = S_md[a_pos]
            for b_pos in np.argsort(-row)[:3]:
                if row[b_pos] < 0.88:
                    break
                ib = active_mds[int(b_pos)]
                if meta_records[ia]["ref_no"] != meta_records[ib]["ref_no"]:
                    sibling_edges.append((ia, ib, float(row[b_pos]), 3))

    T_sibling = _build_csr(n_docs, sibling_edges)

    # ---------------- Build Circular & Operational Families Table (numeric)
    # Every document belongs to at most one primary family (priority: entity_siblings > edition_chain >
    # mcb_procedure > mcb_reference > mcb_aml_advisory > rbi_supersession_chain).
    families: list[dict[str, Any]] = []
    doc_family_id = np.full(n_docs, -1, dtype=np.int32)

    def _register_family(kind_name: str, members: list[int], tag: str = "") -> None:
        uniq = sorted({m for m in members if 0 <= m < n_docs})
        if not uniq:
            return
        fid = len(families)
        # Sort members by eff_year ascending, then doc_idx.
        uniq.sort(key=lambda i: (doc_eff_year[i] if np.isfinite(doc_eff_year[i]) else -1e9, i))
        cent = Z_doc_body[uniq].mean(axis=0)
        cent /= max(float(np.linalg.norm(cent)), 1e-12)
        families.append({
            "family_id": fid,
            "kind_id": FAMILY_KIND_TO_ID[kind_name],
            "kind": kind_name,
            "tag": tag,
            "members": uniq,
            "centroid": cent.astype(np.float32),
        })
        for m in uniq:
            if doc_family_id[m] == -1:
                doc_family_id[m] = fid

    for k_id, members in edition_families:
        ref_tag = meta_records[members[0]]["ref_no"]
        _register_family("rbi_edition_chain", members, tag=ref_tag)
    for k_id, members in sibling_families:
        _register_family("rbi_entity_siblings", members, tag=meta_records[members[0]]["title"][:60])
    for code, members in sorted(mcb_sr_families.items()):
        _register_family("mcb_procedure_family", members, tag=f"MCB/{code}")
    for rkey, members in sorted(mcb_ref_families.items()):
        _register_family("mcb_reference_family", members, tag=f"MCB/REF/{rkey}")
    if mcb_aml_docs:
        _register_family("mcb_aml_advisory_family", mcb_aml_docs, tag="MCB/AML/ADV")

    # Connected components of strong RBI supersession chains not yet assigned a family.
    parent_uf = list(range(n_docs))

    def _find(x: int) -> int:
        while parent_uf[x] != x:
            parent_uf[x] = parent_uf[parent_uf[x]]
            x = parent_uf[x]
        return x

    for s, d, _w, k in sup_edges:
        if k == EDGE_SUPERSEDES_STRONG:
            parent_uf[_find(s)] = _find(d)
    sup_comps: dict[int, list[int]] = defaultdict(list)
    for i in range(n_docs):
        if meta_records[i]["source"] == "rbi":
            sup_comps[_find(i)].append(i)
    for members in sup_comps.values():
        if len(members) >= 2 and any(doc_family_id[m] == -1 for m in members):
            _register_family("rbi_supersession_chain", members, tag=meta_records[members[-1]]["ref_no"])

    # ---------------- Build Cross-Document Bridge Operator (T_bridge)
    bridge_edges: list[tuple[int, int, float, int]] = []

    # 1. Regulatory-basis bridges: encode ONLY the ~13 unique cited instrument phrases with BGE-small
    #    (<0.5s) and match them directly in precomputed BGE latent space against active Indian
    #    regulatory documents (rbi + fiuind) via Z_doc_head + Z_doc_body (zero doc re-encoding!).
    if all_reg_phrases:
        phrase_list = sorted(all_reg_phrases)
        P_vec = encoder.encode_queries(phrase_list, use_query_prefix=True)
        indian_reg_idxs = [
            i for i in range(n_docs)
            if meta_records[i]["source"] in ("rbi", "fiuind")
            and doc_status_id[i] == STATUS_TO_ID["active"]
        ]
        H_reg_vec = Z_doc_head[indian_reg_idxs]
        B_reg_vec = Z_doc_body[indian_reg_idxs]
        sim_mat = 0.65 * (P_vec @ H_reg_vec.T) + 0.35 * (P_vec @ B_reg_vec.T)
        phrase_targets: dict[str, list[tuple[int, float]]] = {}
        for pi, phrase in enumerate(phrase_list):
            row = sim_mat[pi]
            order = np.argsort(-row)
            picked: list[tuple[int, float]] = []
            seen_scopes: set[str] = set()
            for pos in order[:40]:
                sc = float(row[pos])
                if sc < 0.64:
                    break
                di = indian_reg_idxs[int(pos)]
                ent = meta_records[di]["entity_scope"]
                # Skip clearly non-commercial-bank parallel directions when Commercial Banks is relevant.
                if ent and ent not in ("Commercial Banks", "") and any(
                    meta_records[x]["entity_scope"] in ("Commercial Banks", "") for x, _ in picked
                ):
                    continue
                if ent and ent in seen_scopes and len(picked) >= 2:
                    continue
                picked.append((di, sc))
                if ent:
                    seen_scopes.add(ent)
                if len(picked) >= 3:
                    break
            phrase_targets[phrase] = picked

        for d_idx, phrases in reg_basis_by_doc.items():
            # Focus bridge outgoing weights on authoritative internal instruments (SOP/Addendum/BC/Ref/AML)
            # so training cases do not flood regulatory links.
            if meta_records[d_idx]["doc_type"] in ("int_training_case", "int_knowledge_base"):
                continue
            for ph in phrases:
                for target_idx, sc in phrase_targets.get(ph, ()):
                    bridge_edges.append((d_idx, target_idx, sc, BRIDGE_REG_BASIS))
                    bridge_edges.append((target_idx, d_idx, sc * 0.65, BRIDGE_REG_BASIS))

    # 2. Intra-family MCB layer links (SOP <-> Product Addendum <-> Branch Circular <-> Quick Ref).
    for code, members in mcb_sr_families.items():
        sops = [i for i in members if meta_records[i]["doc_type"] == "int_sop"]
        adds = [i for i in members if meta_records[i]["doc_type"] == "int_product_addendum"]
        bcs = [i for i in members if meta_records[i]["doc_type"] == "int_branch_circular"]
        qrcs = [i for i in members if meta_records[i]["doc_type"] == "int_quick_reference"]
        # Link SOPs <-> Branch Circulars of the same procedure family (small count, ~5 BCs per family).
        for s in sops:
            for bc in bcs:
                bridge_edges.append((s, bc, 0.85, BRIDGE_FAMILY_LAYER))
                bridge_edges.append((bc, s, 0.85, BRIDGE_FAMILY_LAYER))
            for qrc in qrcs[:1]:
                bridge_edges.append((s, qrc, 0.70, BRIDGE_FAMILY_LAYER))
        # Link each SOP to the top-3 highest head-similarity product addenda in its family, and vice versa.
        if sops and adds:
            S_sa = Z_doc_head[sops] @ Z_doc_head[adds].T
            for si_pos, s in enumerate(sops):
                for ai_pos in np.argsort(-S_sa[si_pos])[:3]:
                    a = adds[int(ai_pos)]
                    w = max(0.55, float(S_sa[si_pos, ai_pos]))
                    bridge_edges.append((s, a, w, BRIDGE_FAMILY_LAYER))
                    bridge_edges.append((a, s, w, BRIDGE_FAMILY_LAYER))

    # 3. Regulatory explicit circular ref_no citation bridges (active -> active, non-supersession).
    for s_idx, cited_ref in explicit_cit_refs:
        targets = ref_no_groups.get(cited_ref, [])
        if 1 <= len(targets) <= 2:
            for t_idx in targets:
                if t_idx != s_idx:
                    bridge_edges.append((s_idx, t_idx, 0.72, BRIDGE_CIT_REF))

    T_bridge = _build_csr(n_docs, bridge_edges)
    t_graph = time.perf_counter() - t_graph_start
    print(f"[ingest 4/5] Built graphs & families in {t_graph:.1f}s (sup={len(T_sup['indices'])}, sib={len(T_sibling['indices'])}, bridge={len(T_bridge['indices'])}, fam={len(families)})", flush=True)

    # Pack family CSR arrays.
    fam_indptr = np.zeros(len(families) + 1, dtype=np.int32)
    fam_members_l: list[int] = []
    fam_kinds = np.zeros(len(families), dtype=np.int8)
    fam_centroids = np.zeros((len(families), EMBED_DIM), dtype=np.float16)
    fam_tags: list[str] = []
    for f in families:
        fi = f["family_id"]
        fam_kinds[fi] = f["kind_id"]
        fam_centroids[fi] = f["centroid"].astype(np.float16)
        fam_members_l.extend(f["members"])
        fam_indptr[fi + 1] = len(fam_members_l)
        fam_tags.append(f["tag"])

    return {
        "pins": pins,
        "timings": {
            "verify_pins_s": round(t_pin, 3),
            "latent_pooling_s": round(t_pool, 3),
            "graph_and_families_s": round(t_graph, 3),
        },
        "counts": {
            "admissible_docs": n_docs,
            "excluded_docs": len(excluded_docs),
            "eligible_units": total_eligible_units,
            "sections": n_secs,
            "boilerplate_prototypes": len(boilerplate_protos),
            "sup_edges": len(T_sup["indices"]),
            "sibling_edges": len(T_sibling["indices"]),
            "bridge_edges": len(T_bridge["indices"]),
            "families": len(families),
        },
        "latent": {
            "Z_doc_head": Z_doc_head.astype(np.float16),
            "Z_doc_body": Z_doc_body.astype(np.float16),
            "doc_disp": doc_disp,
            "doc_year": doc_year,
            "doc_eff_year": doc_eff_year,
            "doc_issuer_id": doc_issuer_id,
            "doc_type_id": doc_type_id,
            "doc_stratum_id": doc_stratum_id,
            "doc_status_id": doc_status_id,
            "doc_unit_start": doc_unit_start,
            "doc_unit_end": doc_unit_end,
            "doc_auth_scores": doc_auth_scores.astype(np.float16),
            "doc_auth_anchors": doc_auth_anchors,
            "doc_auth_flags": doc_auth_flags,
            "doc_family_id": doc_family_id,
            "W_auth": W_auth.astype(np.float32),
            "boilerplate_protos": boilerplate_protos.astype(np.float16),
            "Z_sec": Z_sec,
            "sec_doc": sec_doc,
            "sec_u_start": sec_u_start,
            "sec_u_end": sec_u_end,
            "sec_byte_start": sec_byte_start,
            "sec_byte_end": sec_byte_end,
            "T_sup_indptr": T_sup["indptr"],
            "T_sup_indices": T_sup["indices"],
            "T_sup_weights": T_sup["weights"].astype(np.float16),
            "T_sup_kinds": T_sup["kinds"],
            "T_sib_indptr": T_sibling["indptr"],
            "T_sib_indices": T_sibling["indices"],
            "T_sib_weights": T_sibling["weights"].astype(np.float16),
            "T_sib_kinds": T_sibling["kinds"],
            "T_br_indptr": T_bridge["indptr"],
            "T_br_indices": T_bridge["indices"],
            "T_br_weights": T_bridge["weights"].astype(np.float16),
            "T_br_kinds": T_bridge["kinds"],
            "fam_indptr": fam_indptr,
            "fam_members": np.asarray(fam_members_l, dtype=np.int32),
            "fam_kinds": fam_kinds,
            "fam_centroids": fam_centroids,
        },
        "meta_records": meta_records,
        "fam_tags": fam_tags,
    }
