"""Command-line interface for Atlas Library v1."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Sequence

from .core import Atlas
from .safety import read_jsonl


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="atlas",
        description="Atlas Library v1 — persistent latent orientation map over whole corpora.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_build = sub.add_parser("build", help="Build a persistent versioned latent atlas on disk.")
    p_build.add_argument("source", help="Precomputed enc_full corpus name, corpus directory, or RFC sqlite path.")
    p_build.add_argument("out_dir", type=Path, help="Output directory for the persisted atlas.")
    p_build.add_argument("--encoder", default="auto", choices=("auto", "bge_isolated", "nomic_isolated", "nomic_late"))
    p_build.add_argument("--mode", default="isolated", choices=("isolated", "late", "both"))
    p_build.add_argument("--include-late", action="store_true", help="Attach optional nomic_late bank when available.")
    p_build.add_argument("--k-fine", type=int, default=None)
    p_build.add_argument("--k-coarse", type=int, default=None)
    p_build.add_argument("--corpus-id", default=None)
    p_build.add_argument("--rfc-pin", default=None, help="Optional RFC snapshot label (e.g. G0, G1, G4) or hex pin.")
    p_build.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
    p_build.add_argument("--skip-hash-check", action="store_true")
    p_build.add_argument("--overwrite", action="store_true")

    p_map = sub.add_parser("map", help="Query a persisted atlas for an orientation map.")
    p_map.add_argument("atlas_dir", type=Path)
    p_map.add_argument("query", help="Natural-language query.")
    p_map.add_argument("-k", "--k-regions", type=int, default=5)
    p_map.add_argument("--bank", default="default", choices=("default", "isolated", "late", "both"))
    p_map.add_argument("--scan-mode", default="auto", choices=("auto", "exact", "hierarchical"))
    p_map.add_argument("--summarizer", default="none", choices=("none", "hydrogen"))
    p_map.add_argument("--max-reps", type=int, default=3)
    p_map.add_argument("--pin", default=None)
    p_map.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
    p_map.add_argument("--skip-vector-hash", action="store_true", help="Verify manifest/latent/envelopes/index only.")
    p_map.add_argument("--json", action="store_true", dest="as_json")

    p_mm = sub.add_parser("map-many", help="Map several query phrasings in ONE cheap batched call.")
    p_mm.add_argument("atlas_dir", type=Path)
    p_mm.add_argument("queries", nargs="+", help="One or more query phrasings.")
    p_mm.add_argument("-k", "--k-regions", type=int, default=4)
    p_mm.add_argument("--bank", default="default", choices=("default", "isolated", "late", "both"))
    p_mm.add_argument("--scan-mode", default="auto", choices=("auto", "exact", "hierarchical"))
    p_mm.add_argument("--summarizer", default="none", choices=("none", "hydrogen"))
    p_mm.add_argument("--max-reps", type=int, default=3)
    p_mm.add_argument("--pin", default=None)
    p_mm.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
    p_mm.add_argument("--skip-vector-hash", action="store_true")
    p_mm.add_argument("--json", action="store_true", dest="as_json")

    p_open = sub.add_parser("open", help="Open a pointer and verify exact source bytes.")
    p_open.add_argument("atlas_dir", type=Path)
    p_open.add_argument("pointer", help="Pointer string (<doc_id>@<start>-<end>, atlas:// URI, or <doc_id>).")
    p_open.add_argument("--pin", default=None)
    p_open.add_argument("--context-bytes", type=int, default=0)
    p_open.add_argument("--max-bytes", type=int, default=None)
    p_open.add_argument("--json", action="store_true", dest="as_json")

    p_upd = sub.add_parser("update", help="Apply a versioned latent update (add/remove docs).")
    p_upd.add_argument("atlas_dir", type=Path)
    p_upd.add_argument("--add-file", action="append", default=[], type=Path, help="Text file to add (repeatable).")
    p_upd.add_argument("--add-jsonl", type=Path, default=None, help="JSONL of {doc_id, text, title?, type?, date?, status?}.")
    p_upd.add_argument("--remove", action="append", default=[], help="doc_id to remove/withdraw (repeatable).")
    p_upd.add_argument("--expected-pin", default=None)
    p_upd.add_argument("--event", default=None)
    p_upd.add_argument("--device", default="cpu", choices=("cpu", "cuda"))

    p_info = sub.add_parser("info", help="Show atlas stats and version metadata.")
    p_info.add_argument("atlas_dir", type=Path)
    p_info.add_argument("--pin", default=None)

    p_ver = sub.add_parser("verify", help="Verify all SHA-256 pins in an atlas.")
    p_ver.add_argument("atlas_dir", type=Path)
    p_ver.add_argument("--pin", default=None)
    p_ver.add_argument("--no-source-blobs", action="store_true")

    p_hist = sub.add_parser("history", help="List committed version pins.")
    p_hist.add_argument("atlas_dir", type=Path)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    if args.command == "build":
        with Atlas.build(
            args.source,
            args.out_dir,
            encoder=args.encoder,
            mode=args.mode,
            include_late=args.include_late,
            k_fine=args.k_fine,
            k_coarse=args.k_coarse,
            corpus_id=args.corpus_id,
            rfc_pin=args.rfc_pin,
            device=args.device,
            verify_source_hashes=not args.skip_hash_check,
            overwrite=args.overwrite,
        ) as atlas:
            print(json.dumps(atlas.stats(), indent=2, ensure_ascii=False))
        return 0

    if args.command == "map":
        with Atlas.load(
            args.atlas_dir,
            pin=args.pin,
            verify_hashes=True,
            verify_vectors=not args.skip_vector_hash,
            device=args.device,
        ) as atlas:
            omap = atlas.map(
                args.query,
                k_regions=args.k_regions,
                bank=args.bank,
                scan_mode=args.scan_mode,
                summarizer=args.summarizer,
                max_representatives=args.max_reps,
            )
        if args.as_json:
            print(omap.to_json(indent=2))
        else:
            print(omap.text)
        return 0

    if args.command == "map-many":
        with Atlas.load(
            args.atlas_dir,
            pin=args.pin,
            verify_hashes=True,
            verify_vectors=not args.skip_vector_hash,
            device=args.device,
        ) as atlas:
            mmap = atlas.map_many(
                args.queries,
                k_regions=args.k_regions,
                bank=args.bank,
                scan_mode=args.scan_mode,
                summarizer=args.summarizer,
                max_representatives=args.max_reps,
            )
        if args.as_json:
            print(mmap.to_json(indent=2))
        else:
            print(mmap.text)
        return 0

    if args.command == "open":
        with Atlas.load(
            args.atlas_dir,
            pin=args.pin,
            verify_hashes=True,
            verify_vectors=False,
            load_vectors=False,
        ) as atlas:
            opened = atlas.open(
                args.pointer,
                pin=args.pin,
                context_bytes=args.context_bytes,
                max_bytes=args.max_bytes,
            )
        if args.as_json:
            print(json.dumps(opened.to_dict(), indent=2, ensure_ascii=False))
        else:
            print(f"# {opened.pointer} | {opened.title} ({opened.doc_type}, {opened.date or 'undated'}, {opened.status})")
            print(f"# uri={opened.pointer_uri}")
            print(f"# pin={opened.version_pin[:12]} doc_sha256={opened.doc_sha256[:16]} span_sha256={opened.span_sha256[:16]}")
            print(opened.text)
        return 0

    if args.command == "update":
        with Atlas.load(args.atlas_dir, verify_hashes=True, device=args.device) as atlas:
            add_items = list(args.add_file)
            if args.add_jsonl is not None:
                add_items.extend(read_jsonl(args.add_jsonl))
            with atlas.update(
                add=add_items or None,
                remove=args.remove or None,
                expected_pin=args.expected_pin,
                event=args.event,
            ) as updated:
                print(json.dumps(updated.stats(), indent=2, ensure_ascii=False))
        return 0

    if args.command == "info":
        with Atlas.load(
            args.atlas_dir, pin=args.pin, verify_hashes=True, verify_vectors=False, load_vectors=False
        ) as atlas:
            print(json.dumps(atlas.stats(), indent=2, ensure_ascii=False))
        return 0

    if args.command == "verify":
        with Atlas.load(
            args.atlas_dir, pin=args.pin, verify_hashes=False, verify_vectors=False, load_vectors=False
        ) as atlas:
            receipt = atlas.verify(check_source_blobs=not args.no_source_blobs)
            print(json.dumps(receipt, indent=2, ensure_ascii=False))
        return 0

    if args.command == "history":
        with Atlas.load(
            args.atlas_dir, verify_hashes=True, verify_vectors=False, load_vectors=False
        ) as atlas:
            print(json.dumps(atlas.history(), indent=2, ensure_ascii=False))
        return 0

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
