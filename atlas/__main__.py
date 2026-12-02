"""CLI entrypoint for the Latent Atlas — usable directly by Antigravity, Claude Code, Codex, or any harness.

Commands:
  python -m atlas build    <corpus_dir> --out <atlas_dir> [--encoder hash|nomic|bge]
  python -m atlas orient   <atlas_dir>  "<question>"      [--k 12] [--json]
  python -m atlas maintain <atlas_dir>  [--add <path>...] [--withdraw <source_id>...] [--enrich] [--rotate]
  python -m atlas info     <atlas_dir>
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from .chunk import iter_directory_sources
from .embed import (
    Encoder,
    HashingEncoder,
    LocalTransformerEncoder,
    discover_default_bge_snapshot,
    discover_default_nomic_snapshot,
)
from .engine import Atlas


def _make_encoder(name: str, dim: int = 256) -> Encoder:
    if name == "hash":
        return HashingEncoder(dim=dim)
    if name == "nomic":
        snap = discover_default_nomic_snapshot()
        if snap is None:
            raise SystemExit("Local nomic-embed-text-v1.5 snapshot not found in HF cache.")
        return LocalTransformerEncoder(snap, dim=dim, matryoshka=True)
    if name == "bge":
        snap = discover_default_bge_snapshot()
        if snap is None:
            raise SystemExit("Local bge-small-en-v1.5 snapshot not found in HF cache.")
        return LocalTransformerEncoder(
            snap,
            dim=dim,
            doc_prefix="",
            query_prefix="Represent this sentence for searching relevant passages: ",
            trust_remote_code=False,
            matryoshka=False,
        )
    raise SystemExit(f"Unknown encoder '{name}' (use: hash, nomic, bge)")


def _infer_encoder_from_manifest(atlas_dir: Path, override: str | None) -> Encoder:
    import re

    meta = json.loads((atlas_dir / "manifest.json").read_text(encoding="utf-8"))
    dim = int(meta["dim"])
    enc_id = str(meta.get("encoder_id", ""))
    if override:
        enc = _make_encoder(override, dim=dim)
        if enc_id and enc.model_id != enc_id:
            raise SystemExit(
                f"Encoder mismatch: manifest requires {enc_id!r}, override produced {enc.model_id!r}."
            )
        return enc
    m_hash = re.fullmatch(r"hash-v1:d=(\d+):s=(\d+)", enc_id)
    if m_hash:
        return HashingEncoder(dim=int(m_hash.group(1)), seed=int(m_hash.group(2)))
    if enc_id == "hash-v1":
        return HashingEncoder(dim=dim)
    if "nomic" in enc_id.lower():
        return _make_encoder("nomic", dim=dim)
    if "bge" in enc_id.lower():
        return _make_encoder("bge", dim=dim)
    raise SystemExit(
        f"Cannot restore encoder for manifest encoder_id={enc_id!r} (fail-closed; refusing silent HashingEncoder fallback)."
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m atlas", description="Free-flowing Latent Atlas CLI")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_build = sub.add_parser("build", help="Build a fresh Latent Atlas from any directory")
    p_build.add_argument("corpus_dir", type=Path)
    p_build.add_argument("--out", type=Path, required=True)
    p_build.add_argument("--encoder", choices=("hash", "nomic", "bge"), default="hash")
    p_build.add_argument("--dim", type=int, default=256)
    p_build.add_argument("--no-moments", action="store_true")

    p_orient = sub.add_parser("orient", help="Orient over an existing Latent Atlas (zero raw file reads)")
    p_orient.add_argument("atlas_dir", type=Path)
    p_orient.add_argument("query", type=str)
    p_orient.add_argument("--k", type=int, default=12)
    p_orient.add_argument("--steps", type=int, default=3)
    p_orient.add_argument("--quota", type=int, default=4)
    p_orient.add_argument("--encoder", choices=("hash", "nomic", "bge"), default=None)
    p_orient.add_argument("--json", action="store_true", dest="as_json")

    p_maint = sub.add_parser("maintain", help="Incrementally add, edit, withdraw, sync, enrich, or rotate an Atlas")
    p_maint.add_argument("atlas_dir", type=Path)
    p_maint.add_argument("--add", type=Path, action="append", default=[])
    p_maint.add_argument("--root", type=Path, default=None, help="Base dir for relative source_ids")
    p_maint.add_argument("--sync", type=Path, default=None, help="Sync Atlas incrementally against a live directory")
    p_maint.add_argument("--withdraw", type=str, action="append", default=[])
    p_maint.add_argument("--enrich", action="store_true")
    p_maint.add_argument("--rotate", action="store_true")
    p_maint.add_argument("--encoder", choices=("hash", "nomic", "bge"), default=None)

    p_info = sub.add_parser("info", help="Show manifest metadata and active counts")
    p_info.add_argument("atlas_dir", type=Path)

    args = parser.parse_args(argv)

    if args.cmd == "build":
        enc = _make_encoder(args.encoder, dim=args.dim)
        atlas = Atlas.build_directory(
            args.corpus_dir, encoder=enc, enable_moments=not args.no_moments
        )
        manifest = atlas.save(args.out)
        rep = atlas.snapshot.drift_report()
        print(
            json.dumps(
                {
                    "manifest": str(manifest),
                    "encoder_id": atlas.snapshot.encoder_id,
                    "epoch_id": rep.epoch_id,
                    "data_version": rep.data_version,
                    "active_units": rep.active_units,
                    "sources": len(atlas.snapshot.source_to_units),
                },
                indent=2,
            )
        )
        return 0

    if args.cmd == "orient":
        enc = _infer_encoder_from_manifest(args.atlas_dir, args.encoder)
        atlas = Atlas.load(args.atlas_dir, encoder=enc)
        res = atlas.orient(args.query, k=args.k, steps=args.steps, transport_quota=args.quota)
        if args.as_json:
            print(json.dumps(res.to_dict(), indent=2))
        else:
            print(res.orientation_text)
            print("\nVerified Pointers (open directly with your own file tool):")
            for p, role, sc in zip(res.pointers, res.pointer_roles, res.pointer_scores):
                print(
                    f"  [{role:6s} {sc:.3f}] {p.source_id} bytes[{p.byte_start}:{p.byte_end}] "
                    f"sha256={p.sha256[:12]} (e{p.epoch_id}.v{p.data_version})"
                )
        return 0

    if args.cmd == "maintain":
        enc = _infer_encoder_from_manifest(args.atlas_dir, args.encoder)
        atlas = Atlas.load(args.atlas_dir, encoder=enc)
        adds: list[tuple[str, bytes]] = []
        withdraws: list[str] = list(args.withdraw)
        if args.sync is not None:
            from .chunk import sha256_bytes

            live_sources = dict(iter_directory_sources(str(args.sync)))
            # Existing source -> source_version (first 16 hex of full-file sha256)
            existing_ver: dict[str, str] = {}
            for sid, uids in atlas.snapshot.source_to_units.items():
                if uids:
                    existing_ver[sid] = atlas.snapshot.pointers[uids[0]].source_version
            for sid, raw in live_sources.items():
                cur_ver = sha256_bytes(raw)[:16]
                if existing_ver.get(sid) != cur_ver:
                    adds.append((sid, raw))
            for sid in existing_ver:
                if sid not in live_sources:
                    withdraws.append(sid)
        base = args.root.resolve() if args.root else None
        for p in args.add:
            rp = p.resolve()
            if rp.is_dir():
                adds.extend(iter_directory_sources(str(rp)))
            elif rp.is_file():
                sid = rp.relative_to(base).as_posix() if base and rp.is_relative_to(base) else rp.name
                adds.append((sid, rp.read_bytes()))
        rep = atlas.maintain(
            add_or_edit_sources=adds,
            withdraw_sources=withdraws,
            enrich=args.enrich,
            rotate_epoch=args.rotate,
        )
        if args.sync is not None and not args.rotate and rep.recommend_rotate:
            rep = atlas.maintain(rotate_epoch=True)
        atlas.save(args.atlas_dir)
        print(json.dumps(rep.__dict__, indent=2))
        return 0

    if args.cmd == "info":
        meta = json.loads((args.atlas_dir / "manifest.json").read_text(encoding="utf-8"))
        print(
            json.dumps(
                {
                    "format": meta.get("format"),
                    "encoder_id": meta.get("encoder_id"),
                    "dim": meta.get("dim"),
                    "epoch_id": meta.get("epoch_id"),
                    "data_version": meta.get("data_version"),
                    "total_unit_records": meta.get("n_units", len(meta.get("pointers", []))),
                    "epoch_unit_count": meta.get("epoch_unit_count"),
                    "retired_in_epoch": meta.get("retired_in_epoch"),
                },
                indent=2,
            )
        )
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
