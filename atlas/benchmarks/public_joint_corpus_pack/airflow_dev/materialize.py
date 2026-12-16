#!/usr/bin/env python3
"""Fetch and verify the pinned Airflow dev corpus and its exact writer views.

Example:
    python materialize.py --output /tmp/airflow-loops-dev

The judge rubric is intentionally not copied into the materialized reader corpus.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
import urllib.request


HERE = Path(__file__).resolve().parent
USER_AGENT = "Latent-Space-Reasoning-public-corpus-materializer/1.0"


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def git_blob_sha(data: bytes) -> str:
    header = f"blob {len(data)}\0".encode("ascii")
    return hashlib.sha1(header + data).hexdigest()


def fetch(url: str) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=60) as response:
        return response.read()


def canonical_universe(manifest: dict) -> bytes:
    spec = manifest["snapshot"]["source_universe_digest_spec"]
    keys = spec["properties_in_order"]
    rows = []
    for source in sorted(manifest["sources"], key=lambda row: row["source_id"]):
        rows.append({key: source[key] for key in keys if key in source})
    return json.dumps(rows, ensure_ascii=False, separators=(",", ":")).encode("utf-8")


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def materialize(output: Path) -> dict:
    manifest_path = HERE / "source_manifest.json"
    map_path = HERE / "writer_view_map.json"
    queries_path = HERE / "queries.json"
    manifest = load_json(manifest_path)
    writer_map = load_json(map_path)
    queries = load_json(queries_path)

    universe = canonical_universe(manifest)
    if sha256(universe) != manifest["snapshot"]["source_universe_sha256"]:
        raise ValueError("source-universe digest mismatch")
    if len(universe) != manifest["snapshot"]["source_universe_digest_spec"]["canonical_byte_count"]:
        raise ValueError("source-universe canonical byte count mismatch")

    map_bytes = map_path.read_bytes()
    serialization = manifest["snapshot"]["serialization"]
    if sha256(map_bytes) != serialization["writer_view_map_sha256"]:
        raise ValueError("writer-view map digest mismatch")
    if len(map_bytes) != serialization["writer_view_map_byte_count"]:
        raise ValueError("writer-view map byte count mismatch")

    if writer_map["pack_id"] != manifest["pack_id"] or queries["pack_id"] != manifest["pack_id"]:
        raise ValueError("pack ID mismatch")
    sources = {row["source_id"]: row for row in manifest["sources"]}
    entries = {row["source_id"]: row for row in writer_map["entries"]}
    ordered_ids = sorted(sources)
    if list(row["source_id"] for row in writer_map["entries"]) != ordered_ids:
        raise ValueError("writer-map entries are not in canonical source order")
    if set(entries) != set(sources):
        raise ValueError("writer-map source inventory mismatch")

    prepared: dict[str, tuple[bytes, bytes]] = {}
    report_sources = []
    for source_id in ordered_ids:
        source = sources[source_id]
        entry = entries[source_id]
        raw = fetch(source["url"])
        if len(raw) != source["byte_count"] or sha256(raw) != source["raw_sha256"]:
            raise ValueError(f"pinned upstream byte mismatch: {source_id}")
        if git_blob_sha(raw) != source["git_blob_sha"]:
            raise ValueError(f"Git blob mismatch: {source_id}")
        if entry["parent_source_sha256"] != source["raw_sha256"]:
            raise ValueError(f"writer-map parent hash mismatch: {source_id}")

        match = re.fullmatch(r"raw byte range \[(\d+),\s*(\d+)\)", source["scope"])
        if match:
            start, end = map(int, match.groups())
            body = raw[start:end]
            body_hash = source["slice_sha256"]
            if end - start != source["slice_byte_count"]:
                raise ValueError(f"declared slice length mismatch: {source_id}")
        else:
            start, end = 0, len(raw)
            body = raw
            body_hash = source["raw_sha256"]
        if sha256(body) != body_hash:
            raise ValueError(f"selected body hash mismatch: {source_id}")
        if entry["parent_source_byte_range"] != [start, end]:
            raise ValueError(f"writer-map parent range mismatch: {source_id}")
        if entry["selected_body_byte_count"] != len(body) or entry["selected_body_sha256"] != body_hash:
            raise ValueError(f"writer-map body identity mismatch: {source_id}")
        body.decode("utf-8", errors="strict")

        expected_prefix = (
            "[SOURCE]\n"
            f"source_id={source_id}\n"
            f"title={entry['title']}\n"
            f"release={source['release']}\n"
            f"canonical_url={source['url']}\n"
            f"body_byte_count={len(body)}\n"
            "[BODY]\n"
        )
        expected_suffix = "\n[/SOURCE]\n"
        prefix = entry["writer_prefix_ascii"].encode("ascii")
        suffix = entry["writer_suffix_ascii"].encode("ascii")
        if entry["writer_prefix_ascii"] != expected_prefix or entry["writer_suffix_ascii"] != expected_suffix:
            raise ValueError(f"writer-envelope text mismatch: {source_id}")
        writer = prefix + body + suffix
        body_start = len(prefix)
        body_end = body_start + len(body)
        if entry["writer_body_byte_range"] != [body_start, body_end]:
            raise ValueError(f"writer-body offset mismatch: {source_id}")
        if entry["writer_view_byte_count"] != len(writer) or entry["writer_view_sha256"] != sha256(writer):
            raise ValueError(f"writer-view digest mismatch: {source_id}")

        prepared[source_id] = (raw, writer)
        report_sources.append(
            {
                "source_id": source_id,
                "raw_byte_count": len(raw),
                "raw_sha256": sha256(raw),
                "writer_view_byte_count": len(writer),
                "writer_view_sha256": sha256(writer),
                "writer_body_byte_range": [body_start, body_end],
                "parent_source_byte_range": [start, end],
            }
        )

    license_info = manifest["license"]
    license_bytes = fetch(license_info["source"])
    notice_bytes = fetch(license_info["notice_source"])
    if sha256(license_bytes) != license_info["raw_sha256"]:
        raise ValueError("Apache LICENSE digest mismatch")
    if sha256(notice_bytes) != license_info["notice_raw_sha256"]:
        raise ValueError("Apache NOTICE digest mismatch")

    if output.exists():
        raise FileExistsError(f"output path already exists: {output}")
    output.mkdir(parents=True)
    raw_dir = output / "raw_sources"
    writer_dir = output / "writer_views"
    raw_dir.mkdir()
    writer_dir.mkdir()
    for source_id, (raw, writer) in prepared.items():
        (raw_dir / f"{source_id}.bin").write_bytes(raw)
        (writer_dir / f"{source_id}.bin").write_bytes(writer)
    (output / "LICENSE").write_bytes(license_bytes)
    (output / "NOTICE").write_bytes(notice_bytes)
    (output / "source_manifest.json").write_bytes(manifest_path.read_bytes())
    (output / "writer_view_map.json").write_bytes(map_bytes)
    (output / "queries.json").write_bytes(queries_path.read_bytes())
    report = {
        "pack_id": manifest["pack_id"],
        "status": "materialized_dev_only_not_a_blind_holdout_or_model_result",
        "source_universe_sha256": sha256(universe),
        "writer_view_map_sha256": sha256(map_bytes),
        "judge_rubric_included": False,
        "sources": report_sources,
    }
    (output / "materialization_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path, help="new output directory; must not already exist")
    args = parser.parse_args()
    report = materialize(args.output.resolve())
    print(json.dumps({"output": str(args.output.resolve()), "status": report["status"], "sources": len(report["sources"])}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
