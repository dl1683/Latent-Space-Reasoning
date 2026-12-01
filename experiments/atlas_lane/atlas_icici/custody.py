"""Separate [S] custody and readout store for the ICICI latent atlas.

This layer holds ONLY exact pointers, repaired display titles, publication pins,
and lifecycle availability history. It is NEVER read during latent scoring; it is
consulted solely at final map rendering and byte-verified `open()` readout.
"""
from __future__ import annotations

from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import sqlite3
import time
from typing import Any

import numpy as np

from .schema import (
    ATLAS_SCHEMA_VERSION,
    DOC_TYPES,
    DOC_TYPE_LABELS,
    ENC_FULL_ROOT,
    ISSUERS,
    ISSUER_LABELS,
    KEY_MATERIAL_RE,
    STRATA,
    STRATUM_LABELS,
)


def _derive_region_label(
    r_id: int,
    stratum: str,
    medoid_docs: list[int],
    meta_records: list[dict[str, Any]],
    type_counts: list[int],
    fam_tags: list[str],
    doc_family_id: np.ndarray,
    region_members: np.ndarray,
) -> str:
    """Create a concise human-readable region label from its latent medoids and stratum."""
    prefix = STRATUM_LABELS.get(stratum, stratum)
    # Check if a single MCB family or RBI entity-sibling family dominates the region.
    fams = [int(doc_family_id[int(d)]) for d in region_members if int(doc_family_id[int(d)]) >= 0]
    dom_tag = ""
    if fams:
        top_fid, cnt = Counter(fams).most_common(1)[0]
        if cnt >= max(2, int(0.45 * len(region_members))) and top_fid < len(fam_tags):
            dom_tag = fam_tags[top_fid]

    # Pick the cleanest medoid title as topical anchor.
    med_title = ""
    for di in medoid_docs:
        if 0 <= di < len(meta_records):
            t = meta_records[di]["title"]
            if t and len(t) >= 8:
                med_title = t
                break
    # Trim verbose boilerplate prefixes for crisp region headers.
    for lead in (
        "Reserve Bank of India (",
        "Master Direction - ",
        "Master Direction – ",
        "Master Circular - ",
        "Master Circular – ",
        "SOP - ",
        "Branch Circular ",
        "How do I process ",
        "Case study: ",
        "Quick reference: ",
    ):
        if med_title.startswith(lead) and len(med_title) > len(lead) + 10:
            med_title = med_title[len(lead) :]
            break
    med_short = med_title[:72].rstrip(" ,;:-–(")
    if dom_tag and dom_tag.startswith("MCB/"):
        return f"{prefix}: {dom_tag} — {med_short}" if med_short else f"{prefix}: {dom_tag}"
    if med_short:
        return f"{prefix}: {med_short}"
    return f"{prefix} (Region #{r_id})"


class CustodyStore:
    """SQLite + pinned docs.bin readout store with SHA-256 verification and lifecycle CAS."""

    def __init__(self, atlas_dir: Path, enc_root: Path = ENC_FULL_ROOT):
        self.atlas_dir = Path(atlas_dir)
        self.enc_root = Path(enc_root)
        self.db_path = self.atlas_dir / "custody.sqlite3"
        self.manifest_path = self.atlas_dir / "manifest.json"
        self.manifest = json.loads(self.manifest_path.read_text(encoding="utf-8-sig"))
        self.conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self.conn.row_factory = sqlite3.Row

        # Load lightweight in-memory readout tables (~6 MB total for 17,158 docs).
        self.docs: list[dict[str, Any]] = []
        self.doc_id_to_idx: dict[str, int] = {}
        for row in self.conn.execute("SELECT * FROM documents ORDER BY doc_idx"):
            rec = dict(row)
            self.docs.append(rec)
            self.doc_id_to_idx[rec["doc_id"]] = rec["doc_idx"]

        self.region_labels: dict[int, str] = {
            int(r["region_id"]): r["label"]
            for r in self.conn.execute("SELECT region_id, label FROM region_labels")
        }
        self.fam_tags: dict[int, str] = {
            int(r["family_id"]): r["tag"]
            for r in self.conn.execute("SELECT family_id, tag FROM families")
        }

        # Pinned memory-mapped raw corpus bytes & unit byte spans for exact verified readout.
        self._blob = np.memmap(self.enc_root / "docs.bin", dtype=np.uint8, mode="r")
        with np.load(self.enc_root / "unit_index.npz", allow_pickle=False) as ui:
            self._u_start_byte = ui["start_byte"]
            self._u_end_byte = ui["end_byte"]

        # Optional custom republished payloads stored by (doc_idx, pin_sha256) in lifecycle overrides.
        self._republished_bytes: dict[int, tuple[str, bytes]] = {}
        for row in self.conn.execute(
            "SELECT doc_idx, pin_sha256, payload FROM republished_payloads"
        ):
            self._republished_bytes[int(row["doc_idx"])] = (row["pin_sha256"], bytes(row["payload"]))

    def close(self) -> None:
        self.conn.close()

    @classmethod
    def write_new(
        cls,
        atlas_dir: Path,
        *,
        ingested: dict[str, Any],
        regions_out: dict[str, Any],
        latent_sha256: str,
        latent_bytes: int,
        build_wall_s: float,
        peak_rss_gb: float,
        enc_root: Path = ENC_FULL_ROOT,
    ) -> dict[str, Any]:
        atlas_dir.mkdir(parents=True, exist_ok=True)
        db_path = atlas_dir / "custody.sqlite3"
        tmp_db = atlas_dir / "custody.tmp.sqlite3"
        if tmp_db.exists():
            tmp_db.unlink()

        conn = sqlite3.connect(str(tmp_db))
        conn.executescript(
            """
            CREATE TABLE documents (
                doc_idx INTEGER PRIMARY KEY,
                enc_doc_idx INTEGER NOT NULL,
                doc_id TEXT UNIQUE NOT NULL,
                title TEXT NOT NULL,
                raw_title TEXT NOT NULL,
                source TEXT NOT NULL,
                collection TEXT NOT NULL,
                doc_type TEXT NOT NULL,
                stratum TEXT NOT NULL,
                ref_no TEXT NOT NULL,
                doc_date TEXT NOT NULL,
                updated_date TEXT NOT NULL,
                eff_date TEXT NOT NULL,
                manifest_status TEXT NOT NULL,
                entity_scope TEXT NOT NULL,
                mcb_fam_code TEXT NOT NULL,
                blob_start INTEGER NOT NULL,
                blob_end INTEGER NOT NULL,
                bytes INTEGER NOT NULL,
                sha256 TEXT NOT NULL,
                unit_start INTEGER NOT NULL,
                unit_end INTEGER NOT NULL,
                available INTEGER NOT NULL DEFAULT 1,
                current_pin TEXT NOT NULL
            );
            CREATE TABLE region_labels (
                region_id INTEGER PRIMARY KEY,
                stratum TEXT NOT NULL,
                label TEXT NOT NULL
            );
            CREATE TABLE families (
                family_id INTEGER PRIMARY KEY,
                tag TEXT NOT NULL
            );
            CREATE TABLE publication_journal (
                generation INTEGER PRIMARY KEY,
                parent_generation INTEGER,
                event_type TEXT NOT NULL,
                doc_id TEXT,
                pin_sha256 TEXT,
                created_utc TEXT NOT NULL,
                note TEXT NOT NULL
            );
            CREATE TABLE republished_payloads (
                doc_idx INTEGER PRIMARY KEY,
                pin_sha256 TEXT NOT NULL,
                payload BLOB NOT NULL
            );
            """
        )

        meta_records = ingested["meta_records"]
        conn.executemany(
            """
            INSERT INTO documents (
                doc_idx, enc_doc_idx, doc_id, title, raw_title, source, collection,
                doc_type, stratum, ref_no, doc_date, updated_date, eff_date,
                manifest_status, entity_scope, mcb_fam_code, blob_start, blob_end,
                bytes, sha256, unit_start, unit_end, available, current_pin
            ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,1,?)
            """,
            [
                (
                    r["doc_idx"], r["enc_doc_idx"], r["doc_id"], r["title"], r["raw_title"],
                    r["source"], r["collection"], r["doc_type"], r["stratum"], r["ref_no"],
                    r["doc_date"], r["updated_date"], r["eff_date"], r["manifest_status"],
                    r["entity_scope"], r["mcb_fam_code"], r["blob_start"], r["blob_end"],
                    r["bytes"], r["sha256"], r["unit_start"], r["unit_end"], r["sha256"],
                )
                for r in meta_records
            ],
        )

        rlat = regions_out["latent"]
        ilat = ingested["latent"]
        fam_tags = ingested["fam_tags"]
        conn.executemany(
            "INSERT INTO families (family_id, tag) VALUES (?, ?)",
            [(i, t) for i, t in enumerate(fam_tags)],
        )

        reg_rows = []
        n_regions = len(rlat["R_centroid"])
        for r_id in range(n_regions):
            stratum = STRATA[int(rlat["R_stratum"][r_id])]
            meds = [int(x) for x in rlat["R_medoid_docs"][r_id] if int(x) >= 0]
            lo, hi = int(rlat["R_doc_indptr"][r_id]), int(rlat["R_doc_indptr"][r_id + 1])
            members = rlat["R_doc_members"][lo:hi]
            label = _derive_region_label(
                r_id,
                stratum,
                meds,
                meta_records,
                rlat["R_type_counts"][r_id].tolist(),
                fam_tags,
                ilat["doc_family_id"],
                members,
            )
            reg_rows.append((r_id, stratum, label))
        conn.executemany(
            "INSERT INTO region_labels (region_id, stratum, label) VALUES (?, ?, ?)",
            reg_rows,
        )

        utc_now = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        conn.execute(
            """
            INSERT INTO publication_journal (generation, parent_generation, event_type, doc_id, pin_sha256, created_utc, note)
            VALUES (1, NULL, 'initial_build', NULL, ?, ?, 'Full ICICI persistent latent atlas build')
            """,
            (latent_sha256, utc_now),
        )
        conn.commit()
        conn.close()
        tmp_db.replace(db_path)

        manifest = {
            "schema_version": ATLAS_SCHEMA_VERSION,
            "created_utc": utc_now,
            "corpus": "icici_full",
            "enc_root": str(enc_root),
            "latent_file": "atlas_latent.npz",
            "latent_sha256": latent_sha256,
            "latent_disk_bytes": latent_bytes,
            "custody_db": "custody.sqlite3",
            "custody_disk_bytes": db_path.stat().st_size,
            "upstream_pins": ingested["pins"],
            "counts": {**ingested["counts"], **regions_out["counts"]},
            "timings": {
                **ingested["timings"],
                **regions_out["timings"],
                "total_build_wall_s": round(build_wall_s, 3),
            },
            "peak_rss_gb": round(peak_rss_gb, 3),
            "training_tokens": 0,
            "gpu_hours": 0.0,
        }
        tmp_man = atlas_dir / "manifest.tmp.json"
        tmp_man.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
        tmp_man.replace(atlas_dir / "manifest.json")
        return manifest

    def head_generation(self) -> int:
        row = self.conn.execute("SELECT MAX(generation) FROM publication_journal").fetchone()
        return int(row[0]) if row and row[0] is not None else 0

    def _raw_document_bytes(self, doc_idx: int) -> tuple[bytes, str]:
        if doc_idx in self._republished_bytes:
            pin, data = self._republished_bytes[doc_idx]
            if sha256(data).hexdigest() != pin:
                raise ValueError(f"Republished payload hash mismatch for doc_idx={doc_idx}")
            return data, pin
        rec = self.docs[doc_idx]
        raw = self._blob[rec["blob_start"] : rec["blob_end"]].tobytes()
        if sha256(raw).hexdigest() != rec["sha256"]:
            raise ValueError(f"Pinned ICICI document bytes changed: {rec['doc_id']}")
        return raw, rec["current_pin"]

    def unit_span_bytes(self, unit_idx: int) -> tuple[int, int]:
        return int(self._u_start_byte[unit_idx]), int(self._u_end_byte[unit_idx])

    def read_unit_snippet(self, doc_idx: int, unit_idx: int, *, max_chars: int = 160) -> tuple[str, int, int] | None:
        if unit_idx < 0:
            return None
        rec = self.docs[doc_idx]
        if not rec["available"]:
            return None
        if not (rec["unit_start"] <= unit_idx < rec["unit_end"]):
            return None
        raw, _ = self._raw_document_bytes(doc_idx)
        s_b, e_b = self.unit_span_bytes(unit_idx)
        text = " ".join(raw[s_b:e_b].decode("utf-8", errors="replace").split())
        if KEY_MATERIAL_RE.search(text):
            return None
        return text[:max_chars], s_b, e_b

    def open_span(
        self,
        doc_idx: int,
        start_byte: int,
        end_byte: int,
        *,
        handle: str = "E01",
        max_source_bytes: int | None = None,
        status_label: str | None = None,
    ) -> tuple[dict[str, Any] | None, int]:
        """Byte-verified source span readout matching e2e0/live_icici.py's witness schema."""
        rec = self.docs[doc_idx]
        if not rec["available"]:
            raise ValueError(f"Source {rec['doc_id']} is withdrawn/unavailable at current pin")
        if max_source_bytes is not None and rec["bytes"] > max_source_bytes:
            return None, 0
        raw, pin = self._raw_document_bytes(doc_idx)
        s = max(0, min(int(start_byte), len(raw)))
        e = max(s, min(int(end_byte), len(raw)))
        span = raw[s:e]
        text = span.decode("utf-8", errors="replace")
        if KEY_MATERIAL_RE.search(text):
            raise ValueError(f"Excluded key material detected in {rec['doc_id']}")
        return (
            {
                "ref": handle,
                "source": rec["title"],
                "document_id": rec["doc_id"],
                "ref_no": rec["ref_no"],
                "type": DOC_TYPE_LABELS.get(rec["doc_type"], rec["doc_type"]),
                "date": rec["eff_date"] or rec["doc_date"],
                "status": status_label or rec["manifest_status"],
                "text": text,
                "version": pin,
                "span_sha256": sha256(span).hexdigest(),
                "offset": [s, e],
            },
            len(raw),
        )

    def withdraw_source(self, doc_id: str, *, expected_generation: int | None = None) -> dict[str, Any]:
        """Mark a source unavailable with CAS generation check (never reinstates superseded docs)."""
        doc_idx = self.doc_id_to_idx.get(doc_id)
        if doc_idx is None:
            raise KeyError(f"Unknown document id: {doc_id}")
        cur = self.conn.cursor()
        cur.execute("BEGIN IMMEDIATE")
        try:
            head = cur.execute("SELECT MAX(generation) FROM publication_journal").fetchone()[0]
            if expected_generation is not None and head != expected_generation:
                raise RuntimeError(f"Stale publication head: expected {expected_generation}, got {head}")
            new_gen = int(head) + 1
            utc_now = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
            cur.execute("UPDATE documents SET available = 0 WHERE doc_idx = ?", (doc_idx,))
            cur.execute(
                """
                INSERT INTO publication_journal (generation, parent_generation, event_type, doc_id, pin_sha256, created_utc, note)
                VALUES (?, ?, 'withdraw_source', ?, ?, ?, 'Source marked unavailable; authority chains unchanged')
                """,
                (new_gen, head, doc_id, self.docs[doc_idx]["current_pin"], utc_now),
            )
            self.conn.commit()
        except Exception:
            self.conn.rollback()
            raise
        self.docs[doc_idx]["available"] = 0
        return {"generation": new_gen, "doc_id": doc_id, "doc_idx": doc_idx, "available": False}

    def republish_source(
        self,
        doc_id: str,
        payload: bytes,
        *,
        expected_pin: str | None = None,
        expected_generation: int | None = None,
    ) -> dict[str, Any]:
        """Restore/republish a source only with a verified payload digest and CAS generation check."""
        doc_idx = self.doc_id_to_idx.get(doc_id)
        if doc_idx is None:
            raise KeyError(f"Unknown document id: {doc_id}")
        if not isinstance(payload, (bytes, bytearray)):
            raise TypeError("payload must be bytes")
        new_pin = sha256(payload).hexdigest()
        if expected_pin is not None and new_pin != expected_pin:
            raise ValueError(f"Restoration refused: payload pin {new_pin} != expected {expected_pin}")
        text_check = payload.decode("utf-8", errors="replace")
        if KEY_MATERIAL_RE.search(text_check):
            raise ValueError("Restoration refused: excluded key material in payload")

        cur = self.conn.cursor()
        cur.execute("BEGIN IMMEDIATE")
        try:
            head = cur.execute("SELECT MAX(generation) FROM publication_journal").fetchone()[0]
            if expected_generation is not None and head != expected_generation:
                raise RuntimeError(f"Stale publication head: expected {expected_generation}, got {head}")
            new_gen = int(head) + 1
            utc_now = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
            cur.execute(
                "UPDATE documents SET available = 1, current_pin = ?, bytes = ? WHERE doc_idx = ?",
                (new_pin, len(payload), doc_idx),
            )
            cur.execute(
                "INSERT OR REPLACE INTO republished_payloads (doc_idx, pin_sha256, payload) VALUES (?, ?, ?)",
                (doc_idx, new_pin, sqlite3.Binary(bytes(payload))),
            )
            cur.execute(
                """
                INSERT INTO publication_journal (generation, parent_generation, event_type, doc_id, pin_sha256, created_utc, note)
                VALUES (?, ?, 'republish_source', ?, ?, ?, 'Verified restoration / new publication')
                """,
                (new_gen, head, doc_id, new_pin, utc_now),
            )
            self.conn.commit()
        except Exception:
            self.conn.rollback()
            raise
        self.docs[doc_idx]["available"] = 1
        self.docs[doc_idx]["current_pin"] = new_pin
        self.docs[doc_idx]["bytes"] = len(payload)
        self._republished_bytes[doc_idx] = (new_pin, bytes(payload))
        return {"generation": new_gen, "doc_id": doc_id, "doc_idx": doc_idx, "pin": new_pin, "available": True}
