"""High-level ICICIAtlas facade — designed to be imported by A/e2e0/ and absorbed by A/atlas/."""
from __future__ import annotations

from pathlib import Path
import re
import time
from typing import Any

import numpy as np
import psutil

from .custody import CustodyStore
from .ingest import BGEQueryEncoder, ingest_icici, sha256_file
from .mapper import render_multi_orientation_map, render_orientation_map
from .regions import build_regions
from .schema import DEFAULT_ATLAS_DIR, ENC_FULL_ROOT, ICICI_CORPUS_ROOT
from .state import LatentAtlasState

POINTER_RE = re.compile(r"^([^@\s]+)@(\d+)[–\-](\d+)$")


class ICICIAtlas:
    """Full ICICI persistent latent atlas with clean build/load/orient/map/open/update API."""

    def __init__(
        self,
        atlas_dir: Path,
        state: LatentAtlasState,
        custody: CustodyStore,
        encoder: BGEQueryEncoder | None = None,
    ):
        self.atlas_dir = Path(atlas_dir)
        self.state = state
        self.custody = custody
        self._encoder = encoder

    @property
    def encoder(self) -> BGEQueryEncoder:
        if self._encoder is None:
            self._encoder = BGEQueryEncoder()
        return self._encoder

    @classmethod
    def build(
        cls,
        *,
        corpus_root: Path = ICICI_CORPUS_ROOT,
        enc_root: Path = ENC_FULL_ROOT,
        out_dir: Path = DEFAULT_ATLAS_DIR,
        verify_vectors_sha: bool = True,
        encoder: BGEQueryEncoder | None = None,
    ) -> "ICICIAtlas":
        t0 = time.perf_counter()
        proc = psutil.Process()
        peak_rss = proc.memory_info().rss

        if encoder is None:
            encoder = BGEQueryEncoder()
        ingested = ingest_icici(
            corpus_root=corpus_root,
            enc_root=enc_root,
            encoder=encoder,
            verify_vectors_sha=verify_vectors_sha,
        )
        peak_rss = max(peak_rss, proc.memory_info().rss)

        regions_out = build_regions(ingested)
        print(f"[build 5/5] Built {regions_out['counts']['fine_regions']} fine / {regions_out['counts']['macro_regions']} macro regions in {regions_out['timings']['regions_and_residuals_s']:.1f}s; saving...", flush=True)
        peak_rss = max(peak_rss, proc.memory_info().rss)

        combined_latent = {**ingested["latent"], **regions_out["latent"]}
        state = LatentAtlasState(combined_latent)
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        latent_path = out_dir / "atlas_latent.npz"
        state.save(latent_path)
        latent_sha = sha256_file(latent_path)
        latent_bytes = latent_path.stat().st_size
        peak_rss = max(peak_rss, proc.memory_info().rss)

        build_wall_s = time.perf_counter() - t0
        CustodyStore.write_new(
            out_dir,
            ingested=ingested,
            regions_out=regions_out,
            latent_sha256=latent_sha,
            latent_bytes=latent_bytes,
            build_wall_s=build_wall_s,
            peak_rss_gb=peak_rss / 1e9,
            enc_root=enc_root,
        )
        custody = CustodyStore(out_dir, enc_root=enc_root)
        return cls(out_dir, state, custody, encoder=encoder)

    @classmethod
    def load(
        cls,
        atlas_dir: Path = DEFAULT_ATLAS_DIR,
        *,
        enc_root: Path | None = None,
        encoder: BGEQueryEncoder | None = None,
        verify_latent_sha: bool = False,
    ) -> "ICICIAtlas":
        atlas_dir = Path(atlas_dir)
        manifest_path = atlas_dir / "manifest.json"
        import json

        manifest = json.loads(manifest_path.read_text(encoding="utf-8-sig"))
        resolved_enc = Path(enc_root) if enc_root is not None else Path(manifest["enc_root"])
        latent_path = atlas_dir / manifest["latent_file"]
        if verify_latent_sha:
            actual = sha256_file(latent_path)
            if actual != manifest["latent_sha256"]:
                raise ValueError(f"Latent atlas digest mismatch: {actual} != {manifest['latent_sha256']}")
        state = LatentAtlasState.load(latent_path)
        custody = CustodyStore(atlas_dir, enc_root=resolved_enc)
        # Synchronize live availability mask from custody journal.
        for rec in custody.docs:
            state.doc_available[rec["doc_idx"]] = bool(rec["available"])
        return cls(atlas_dir, state, custody, encoder=encoder)

    def close(self) -> None:
        self.custody.close()

    def encode_query(self, query: str) -> np.ndarray:
        return self.encoder.encode_query(query)

    def orient(
        self,
        query: str,
        *,
        query_vector: np.ndarray | None = None,
        top_regions: int = 6,
        docs_per_region: int = 4,
        use_contrastive: bool = True,
        use_bridges: bool = True,
        use_authority: bool = True,
        use_siblings: bool = True,
        use_stratum_diversity: bool = True,
    ) -> dict[str, Any]:
        t0 = time.perf_counter()
        q_vec = self.encode_query(query) if query_vector is None else query_vector
        t_enc = (time.perf_counter() - t0) * 1000.0
        res = self.state.orient_latent(
            q_vec,
            top_regions=top_regions,
            docs_per_region=docs_per_region,
            use_contrastive=use_contrastive,
            use_bridges=use_bridges,
            use_authority=use_authority,
            use_siblings=use_siblings,
            use_stratum_diversity=use_stratum_diversity,
        )
        res["encode_ms"] = round(t_enc, 2)
        res["total_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
        return res

    def map(
        self,
        query: str,
        *,
        query_vector: np.ndarray | None = None,
        top_regions: int = 6,
        docs_per_region: int = 4,
        concise: bool = False,
        include_cues: bool = True,
        **orient_kwargs: Any,
    ) -> str:
        res = self.orient(
            query,
            query_vector=query_vector,
            top_regions=top_regions,
            docs_per_region=docs_per_region,
            **orient_kwargs,
        )
        return render_orientation_map(query, res, self.custody, concise=concise, include_cues=include_cues)

    def map_multi(
        self,
        queries: list[str],
        *,
        top_regions: int = 7,
        docs_per_region: int = 4,
        concise: bool = False,
        **orient_kwargs: Any,
    ) -> str:
        results = [
            self.orient(q, top_regions=top_regions, docs_per_region=docs_per_region, **orient_kwargs)
            for q in queries
        ]
        return render_multi_orientation_map(queries, results, self.custody, top_regions=top_regions, concise=concise)

    def open(
        self,
        pointer: str,
        *,
        start_byte: int | None = None,
        end_byte: int | None = None,
        handle: str = "E01",
        max_source_bytes: int | None = None,
    ) -> dict[str, Any] | None:
        """Open a verified exact byte span from a pointer like 'rbi-notif-11998@158–298' or a doc_id."""
        m = POINTER_RE.match(pointer.strip())
        if m:
            doc_id = m.group(1)
            sb = int(m.group(2)) if start_byte is None else start_byte
            eb = int(m.group(3)) if end_byte is None else end_byte
        else:
            doc_id = pointer.strip()
            doc_idx_check = self.custody.doc_id_to_idx.get(doc_id)
            if doc_idx_check is None:
                raise KeyError(f"Unknown pointer/doc_id: {pointer}")
            sb = 0 if start_byte is None else start_byte
            eb = min(self.custody.docs[doc_idx_check]["bytes"], sb + 1200) if end_byte is None else end_byte

        doc_idx = self.custody.doc_id_to_idx.get(doc_id)
        if doc_idx is None:
            raise KeyError(f"Unknown document id in pointer: {doc_id}")
        auth = self.state.resolve_authority(doc_idx)
        witness, _ = self.custody.open_span(
            doc_idx,
            sb,
            eb,
            handle=handle,
            max_source_bytes=max_source_bytes,
            status_label=auth["status"],
        )
        return witness

    def authority_context(self, doc_ids: list[str]) -> list[dict[str, Any]]:
        """Return authority status, supersession chains, siblings, and exact pointers for doc_ids."""
        out = []
        for did in doc_ids:
            di = self.custody.doc_id_to_idx.get(did)
            if di is None:
                continue
            auth = self.state.resolve_authority(di)
            rec = self.custody.docs[di]
            entry = {
                **auth,
                "doc_id": did,
                "title": rec["title"],
                "ref_no": rec["ref_no"],
                "date": rec["eff_date"] or rec["doc_date"],
                "current_doc_ids": [self.custody.docs[c]["doc_id"] for c in auth["current_docs"]],
                "current_available_doc_ids": [self.custody.docs[c]["doc_id"] for c in auth["current_available_docs"]],
                "sibling_doc_ids": [self.custody.docs[s]["doc_id"] for s in auth["siblings"]],
            }
            if auth["withdrawal_unit"] >= 0:
                snip = self.custody.read_unit_snippet(di, auth["withdrawal_unit"])
                if snip:
                    entry["withdrawal_pointer"] = f"{did}@{snip[1]}–{snip[2]}"
                    entry["withdrawal_snippet"] = snip[0]
            out.append(entry)
        return out

    def withdraw_source(self, doc_id: str, *, expected_generation: int | None = None) -> dict[str, Any]:
        receipt = self.custody.withdraw_source(doc_id, expected_generation=expected_generation)
        self.state.doc_available[receipt["doc_idx"]] = False
        return receipt

    def republish(
        self,
        doc_id: str,
        payload: bytes,
        *,
        expected_pin: str | None = None,
        expected_generation: int | None = None,
    ) -> dict[str, Any]:
        receipt = self.custody.republish_source(
            doc_id,
            payload,
            expected_pin=expected_pin,
            expected_generation=expected_generation,
        )
        self.state.doc_available[receipt["doc_idx"]] = True
        return receipt

    def update(self, event: str, doc_id: str, **kwargs: Any) -> dict[str, Any]:
        """Unified lifecycle update hook for A/atlas/ absorption."""
        if event == "withdraw":
            return self.withdraw_source(doc_id, expected_generation=kwargs.get("expected_generation"))
        if event == "republish":
            return self.republish(
                doc_id,
                kwargs["payload"],
                expected_pin=kwargs.get("expected_pin"),
                expected_generation=kwargs.get("expected_generation"),
            )
        raise ValueError(f"Unsupported update event: {event}")

    def stats(self) -> dict[str, Any]:
        return {
            "atlas_dir": str(self.atlas_dir),
            "generation": self.custody.head_generation(),
            "latent_resident_mb": round(self.state.resident_bytes() / 1e6, 2),
            "latent_disk_mb": round(self.custody.manifest["latent_disk_bytes"] / 1e6, 2),
            "custody_disk_mb": round(self.custody.manifest["custody_disk_bytes"] / 1e6, 2),
            "counts": self.custody.manifest["counts"],
            "timings": self.custody.manifest["timings"],
            "peak_build_rss_gb": self.custody.manifest["peak_rss_gb"],
            "latent_sha256": self.custody.manifest["latent_sha256"],
        }
