"""Build and query a source-grounded, low-rank corpus atlas."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import tempfile
import time

import numpy as np
import torch

from experiments.joint_corpus_v1.atlas import CorpusAtlas, LowRankCorpusMap
from experiments.joint_corpus_v1.embedder import Qwen3TextEmbedder, chunk_documents


def _read_jsonl(path: Path) -> list[dict]:
    rows = []
    for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"invalid JSON on line {line_no}: {exc}") from exc
        if not isinstance(row, dict):
            raise ValueError(f"line {line_no} must contain a JSON object")
        rows.append(row)
    if not rows:
        raise ValueError("corpus JSONL has no source records")
    return rows


def _source_records(path: Path | None) -> dict[str, dict]:
    if path is None:
        return {}
    indexed = {}
    for row in _read_jsonl(path):
        source_id = row.get("source_id", row.get("id"))
        if source_id is not None:
            indexed[str(source_id)] = row
    return indexed


def _resolve_preview(reference: dict, sources: dict[str, dict]) -> str | None:
    collection = str(reference.get("collection", ""))
    source_id = str(reference.get("source_id", ""))
    prefix = f"{collection}:" if collection else ""
    local_id = source_id[len(prefix) :] if prefix and source_id.startswith(prefix) else source_id
    source = sources.get(local_id)
    if source is None:
        return None
    text = str(source.get("text", ""))
    start = reference.get("start_char")
    end = reference.get("end_char")
    if isinstance(start, int) and isinstance(end, int):
        text = text[start:end]
    return text[:320].replace("\x00", " ") or None


def _hydrate_route(route: dict, sources: dict[str, dict]) -> dict:
    for candidate in route["coarse_source_candidates"][:5]:
        candidate["preview"] = _resolve_preview(candidate, sources)
    for area in route["matching_latent_areas"]:
        for reference in area["representative_sources"]:
            reference["preview"] = _resolve_preview(reference, sources)
    return route


def _hydrate_overview(overview_result: dict, sources: dict[str, dict]) -> dict:
    for area in overview_result["major_latent_areas"]:
        for reference in area["representative_sources"]:
            reference["preview"] = _resolve_preview(reference, sources)
    return overview_result


def _hydrate_needs(route: dict, sources: dict[str, dict]) -> dict:
    for item in route["per_need_routes"]:
        _hydrate_route(item["route"], sources)
    for candidate in route["interleaved_source_candidates"][:5]:
        candidate["preview"] = _resolve_preview(candidate, sources)
    return route


def _embed_with_resume(
    texts: list[str],
    embedder: Qwen3TextEmbedder,
    *,
    cache_dir: Path,
    cache_key: str,
    shard_size: int,
) -> torch.Tensor:
    if shard_size <= 0:
        raise ValueError("embedding shard size must be positive")
    shard_dir = cache_dir / cache_key
    shard_dir.mkdir(parents=True, exist_ok=True)
    parts = []
    for begin in range(0, len(texts), shard_size):
        end = min(begin + shard_size, len(texts))
        target = shard_dir / f"{begin:08d}.npy"
        expected = (end - begin, embedder.width)
        if target.is_file():
            values = np.load(target, allow_pickle=False)
            if values.shape != expected or values.dtype != np.float32:
                target.unlink()
                values = None
        else:
            values = None
        if values is None:
            values = embedder.encode(texts[begin:end], query=False)
            if values.shape != expected:
                raise ValueError("embedder returned a malformed passage shard")
            pending = target.with_suffix(".pending")
            with pending.open("wb") as stream:
                np.save(stream, values, allow_pickle=False)
            os.replace(pending, target)
        parts.append(values)
        print(f"  passage vectors: {end}/{len(texts)}", flush=True)
        time.sleep(0.3)
    return torch.as_tensor(np.concatenate(parts, axis=0))


def build(args: argparse.Namespace) -> None:
    source_path = args.corpus.resolve()
    records = _read_jsonl(source_path)
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    embedder = Qwen3TextEmbedder(
        args.embedder,
        device=str(device),
        batch_size=args.embed_batch_size,
        max_length=args.max_length,
        local_files_only=True,
    )
    chunks = chunk_documents(
        records,
        embedder.tokenizer,
        chunk_tokens=args.chunk_tokens,
        overlap_tokens=args.overlap_tokens,
    )
    print(f"Encoded corpus into {len(chunks)} source-linked passages.", flush=True)
    cache_material = (
        hashlib.sha256(source_path.read_bytes()).hexdigest()
        + Path(embedder.model_path).name
        + str(args.max_length)
        + str(args.chunk_tokens)
        + str(args.overlap_tokens)
    )
    cache_key = hashlib.sha256(cache_material.encode("utf-8")).hexdigest()
    vectors = _embed_with_resume(
        [chunk.text for chunk in chunks],
        embedder,
        cache_dir=args.cache_dir,
        cache_key=cache_key,
        shard_size=args.embed_shard_size,
    )
    source_id = args.collection or source_path.stem
    atlas_rows = []
    for chunk in chunks:
        row = asdict(chunk)
        row["collection"] = source_id
        row["chunk_id"] = f"{source_id}:{chunk.chunk_id}"
        row["source_id"] = f"{source_id}:{chunk.source_id}"
        row.pop("text", None)
        atlas_rows.append(row)

    map_model = LowRankCorpusMap.load(args.map_model, device="cpu")
    atlas = CorpusAtlas.build(
        map_model,
        vectors,
        atlas_rows,
        slot_count=args.slots,
        device=device,
    )
    map_manifest = json.loads(args.map_model.with_suffix(".json").read_text(encoding="utf-8"))
    atlas.metadata["embedding_space"] = map_manifest.get("metadata", {}).get("embedding_space", {})
    atlas.metadata["map_weights_sha256"] = map_manifest["weights_sha256"]
    atlas.metadata["embedder"] = {
        "model": embedder.model_id,
        "snapshot": Path(embedder.model_path).name,
        "max_length": embedder.max_length,
        "query_instruction": embedder.query_text("{text}"),
    }
    atlas.metadata["source_manifest"] = {
        "path_at_build_time": str(source_path),
        "sha256": hashlib.sha256(source_path.read_bytes()).hexdigest(),
        "source_record_count": len(records),
        "chunk_tokens": args.chunk_tokens,
        "overlap_tokens": args.overlap_tokens,
    }
    generation_id = atlas.save(args.atlas_root)
    print(
        json.dumps(
            {
                "atlas_root": str(args.atlas_root.resolve()),
                "generation_id": generation_id,
                "overview": _hydrate_overview(
                    atlas.overview(area_count=12, examples_per_area=2),
                    _source_records(source_path),
                ),
            },
            indent=2,
            ensure_ascii=False,
        ),
        flush=True,
    )


def query(args: argparse.Namespace) -> None:
    device = torch.device(args.device)
    atlas = CorpusAtlas.load(
        args.atlas_root,
        generation_id=args.generation_id,
        device="cpu",
    )
    embedder = Qwen3TextEmbedder(
        args.embedder,
        device=str(device),
        batch_size=1,
        max_length=args.max_length,
        local_files_only=True,
    )
    query_vectors = embedder.encode(args.query, query=True)
    source_records = _source_records(args.source_jsonl)
    if len(args.query) == 1:
        route = atlas.route(
            torch.as_tensor(query_vectors[0]),
            candidate_count=args.candidates,
            slot_count=args.slots,
            examples_per_slot=args.examples_per_slot,
        )
        route = _hydrate_route(route, source_records)
        query_output: str | list[str] = args.query[0]
    else:
        route = atlas.route_needs(
            torch.as_tensor(query_vectors),
            need_ids=[f"need-{index + 1}" for index in range(len(args.query))],
            candidate_count_per_need=args.candidates,
            slot_count=args.slots,
            examples_per_slot=args.examples_per_slot,
        )
        route = _hydrate_needs(route, source_records)
        query_output = args.query
    result = {
        "query": query_output,
        "generation_id": atlas.metadata["generation_id"],
        "route": route,
    }
    print(json.dumps(result, indent=2, ensure_ascii=False))


def overview(args: argparse.Namespace) -> None:
    atlas = CorpusAtlas.load(
        args.atlas_root,
        generation_id=args.generation_id,
        device="cpu",
    )
    view = atlas.overview(area_count=args.areas, examples_per_area=args.examples_per_area)
    view = _hydrate_overview(view, _source_records(args.source_jsonl))
    print(json.dumps(view, indent=2, ensure_ascii=False))


def history(args: argparse.Namespace) -> None:
    root = args.atlas_root
    pointer = root / "CURRENT"
    current = pointer.read_text(encoding="utf-8").strip() if pointer.is_file() else None
    rows = []
    for path in (root / "generations").iterdir():
        if not path.is_dir() or path.name.startswith(".pending-"):
            continue
        manifest_path = path / "manifest.json"
        if not manifest_path.is_file():
            continue
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        rows.append(
            {
                "generation_id": path.name,
                "current": path.name == current,
                "created_unix_ns": manifest.get("created_unix_ns"),
                "source_count": manifest.get("source_count"),
                "source_manifest": manifest.get("source_manifest", {}),
            }
        )
    rows.sort(key=lambda row: row.get("created_unix_ns") or 0)
    print(json.dumps({"atlas_root": str(root.resolve()), "generations": rows}, indent=2))


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    build_parser = commands.add_parser("build", help="encode a JSONL corpus into a persistent atlas")
    build_parser.add_argument("--corpus", type=Path, required=True, help="JSONL rows with id and text")
    build_parser.add_argument("--map-model", type=Path, required=True, help="fitted low-rank map weights")
    build_parser.add_argument("--atlas-root", type=Path, required=True, help="output directory")
    build_parser.add_argument("--embedder", type=Path, required=True, help="local Qwen embedding snapshot")
    build_parser.add_argument("--collection", default=None, help="source collection label")
    build_parser.add_argument("--device", default="cuda")
    build_parser.add_argument("--embed-batch-size", type=int, default=4)
    build_parser.add_argument("--embed-shard-size", type=int, default=128)
    build_parser.add_argument(
        "--cache-dir",
        type=Path,
        default=Path(tempfile.gettempdir()) / "lsr_joint_corpus_atlas_build",
    )
    build_parser.add_argument("--max-length", type=int, default=384)
    build_parser.add_argument("--chunk-tokens", type=int, default=320)
    build_parser.add_argument("--overlap-tokens", type=int, default=48)
    build_parser.add_argument("--slots", type=int, default=48)
    build_parser.set_defaults(func=build)

    query_parser = commands.add_parser("query", help="return a latent route for a question")
    query_parser.add_argument("--atlas-root", type=Path, required=True)
    query_parser.add_argument("--embedder", type=Path, required=True)
    query_parser.add_argument(
        "--query",
        action="append",
        required=True,
        help="question or one harness need; repeat once per independent need",
    )
    query_parser.add_argument("--device", default="cuda")
    query_parser.add_argument("--max-length", type=int, default=384)
    query_parser.add_argument("--source-jsonl", type=Path, default=None, help="optional source file used only for transient previews")
    query_parser.add_argument("--generation-id", default=None, help="read a pinned historical generation")
    query_parser.add_argument("--candidates", type=int, default=100)
    query_parser.add_argument("--slots", type=int, default=4)
    query_parser.add_argument("--examples-per-slot", type=int, default=3)
    query_parser.set_defaults(func=query)

    overview_parser = commands.add_parser("overview", help="show source-backed corpus coverage areas")
    overview_parser.add_argument("--atlas-root", type=Path, required=True)
    overview_parser.add_argument("--areas", type=int, default=12)
    overview_parser.add_argument("--examples-per-area", type=int, default=2)
    overview_parser.add_argument("--source-jsonl", type=Path, default=None)
    overview_parser.add_argument("--generation-id", default=None)
    overview_parser.set_defaults(func=overview)

    history_parser = commands.add_parser("history", help="list retained immutable atlas generations")
    history_parser.add_argument("--atlas-root", type=Path, required=True)
    history_parser.set_defaults(func=history)

    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
