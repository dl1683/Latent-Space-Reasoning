"""Build, query, or revise a persistent joint-corpus latent world."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

import torch
from safetensors.torch import load_file

from experiments.joint_corpus_v1.embedder import Qwen3TextEmbedder, chunk_documents
from experiments.joint_corpus_v1.joint_corpus import (
    JointCorpusModel,
    load_world,
    publish_world,
)


def load_trained_model(path: Path, device: torch.device) -> tuple[JointCorpusModel, dict]:
    manifest_path = path.with_suffix(".json")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("schema") != "lsr-joint-corpus-model-v1":
        raise ValueError("unknown joint-corpus model checkpoint")
    model = JointCorpusModel(**manifest["architecture"])
    model.load_state_dict(load_file(str(path), device="cpu"), strict=True)
    return model.to(device).eval(), manifest


def _records(path: Path) -> list[dict]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _build(args: argparse.Namespace) -> dict:
    device = torch.device(args.device)
    model, checkpoint = load_trained_model(args.model, device)
    if checkpoint.get("embedder_revision") != args.embedder.name:
        raise ValueError("the selected embedder snapshot differs from the trained checkpoint")
    embedder = Qwen3TextEmbedder(
        args.embedder,
        device=str(device),
        batch_size=args.batch_size,
        max_length=args.max_length,
        local_files_only=True,
    )
    source_bytes = args.corpus.read_bytes()
    records = [json.loads(line) for line in source_bytes.decode("utf-8").splitlines() if line.strip()]
    chunks = chunk_documents(
        records,
        embedder.tokenizer,
        chunk_tokens=args.chunk_tokens,
        overlap_tokens=args.overlap_tokens,
    )
    vectors = embedder.encode([chunk.text for chunk in chunks])
    generation_id = publish_world(
        args.world,
        model,
        chunks,
        torch.from_numpy(vectors),
        embedder_id=embedder.model_id,
        embedder_revision=args.embedder.name,
        source_manifest={
            "input_file": str(args.corpus.resolve()),
            "input_sha256": hashlib.sha256(source_bytes).hexdigest(),
            "checkpoint": str(args.model.resolve()),
        },
    )
    return {
        "generation_id": generation_id,
        "chunk_count": len(chunks),
        "world": str(args.world.resolve()),
    }


def _query(args: argparse.Namespace) -> dict:
    device = torch.device(args.device)
    world = load_world(args.world, generation_id=args.generation, device=device)
    embedder_revision = world.metadata["embedder_revision"]
    if args.embedder.name != embedder_revision:
        raise ValueError("the selected embedder snapshot differs from the world")
    embedder = Qwen3TextEmbedder(
        args.embedder,
        device=str(device),
        batch_size=1,
        max_length=args.max_length,
        local_files_only=True,
    )
    query_vector = embedder.encode([args.query], query=True)[0]
    hits = world.query(
        torch.from_numpy(query_vector),
        hops=args.hops,
        include_text=not args.omit_text,
    )
    return {
        "query": args.query,
        "world_generation": world.generation_id,
        "latent_hops": args.hops,
        "evidence": hits,
    }


def _history(args: argparse.Namespace) -> dict:
    world_root = args.world / "generations"
    generations = sorted(
        path.name
        for path in world_root.iterdir()
        if path.is_dir() and not path.name.startswith(".pending-")
    )
    current = (args.world / "CURRENT").read_text(encoding="utf-8").strip()
    return {"current": current, "generations": generations}


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    for command in ("build", "revise"):
        build = subparsers.add_parser(
            command,
            help="build and publish a new immutable corpus generation",
        )
        build.add_argument("--corpus", required=True, type=Path)
        build.add_argument("--world", required=True, type=Path)
        build.add_argument("--model", required=True, type=Path)
        build.add_argument("--embedder", required=True, type=Path)
        build.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
        build.add_argument("--batch-size", type=int, default=8)
        build.add_argument("--max-length", type=int, default=384)
        build.add_argument("--chunk-tokens", type=int, default=320)
        build.add_argument("--overlap-tokens", type=int, default=48)

    query = subparsers.add_parser("query", help="run iterative latent reads against a stored world")
    query.add_argument("--world", required=True, type=Path)
    query.add_argument("--query", required=True)
    query.add_argument("--embedder", required=True, type=Path)
    query.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    query.add_argument("--max-length", type=int, default=384)
    query.add_argument("--hops", type=int, default=2)
    query.add_argument("--generation")
    query.add_argument("--omit-text", action="store_true")

    history = subparsers.add_parser("history", help="list published immutable generations")
    history.add_argument("--world", required=True, type=Path)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    if args.command in {"build", "revise"}:
        result = _build(args)
    elif args.command == "query":
        result = _query(args)
    elif args.command == "history":
        result = _history(args)
    else:
        raise ValueError(f"unsupported command {args.command}")
    json.dump(result, sys.stdout, ensure_ascii=False, indent=2)
    sys.stdout.write("\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
