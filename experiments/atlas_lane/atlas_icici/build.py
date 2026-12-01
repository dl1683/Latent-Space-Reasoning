"""CLI entry point to build and inspect the full ICICI persistent latent atlas."""
from __future__ import annotations

import os
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "4")

import argparse
import json
from pathlib import Path
import sys

# Ensure package import works whether invoked via `python build.py` or `python -m atlas_icici.build`.
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from atlas_icici.atlas import ICICIAtlas
from atlas_icici.schema import DEFAULT_ATLAS_DIR, ENC_FULL_ROOT, ICICI_CORPUS_ROOT


def main() -> None:
    parser = argparse.ArgumentParser(description="Build or query the full ICICI persistent latent atlas.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_build = sub.add_parser("build", help="Build full ICICI atlas from pinned enc_full BGE bank.")
    p_build.add_argument("--corpus-root", type=Path, default=ICICI_CORPUS_ROOT)
    p_build.add_argument("--enc-root", type=Path, default=ENC_FULL_ROOT)
    p_build.add_argument("--out-dir", type=Path, default=DEFAULT_ATLAS_DIR)
    p_build.add_argument("--skip-vectors-sha", action="store_true")

    p_map = sub.add_parser("map", help="Query the persisted ICICI atlas and print an orientation map.")
    p_map.add_argument("query", type=str)
    p_map.add_argument("--atlas-dir", type=Path, default=DEFAULT_ATLAS_DIR)
    p_map.add_argument("--top-regions", type=int, default=6)
    p_map.add_argument("--concise", action="store_true")

    p_stats = sub.add_parser("stats", help="Print build stats and memory footprint.")
    p_stats.add_argument("--atlas-dir", type=Path, default=DEFAULT_ATLAS_DIR)

    args = parser.parse_args()
    if args.cmd == "build":
        atlas = ICICIAtlas.build(
            corpus_root=args.corpus_root,
            enc_root=args.enc_root,
            out_dir=args.out_dir,
            verify_vectors_sha=not args.skip_vectors_sha,
        )
        print(json.dumps(atlas.stats(), indent=2))
        atlas.close()
    elif args.cmd == "map":
        atlas = ICICIAtlas.load(args.atlas_dir)
        print(atlas.map(args.query, top_regions=args.top_regions, concise=args.concise))
        atlas.close()
    elif args.cmd == "stats":
        atlas = ICICIAtlas.load(args.atlas_dir)
        print(json.dumps(atlas.stats(), indent=2))
        atlas.close()


if __name__ == "__main__":
    main()
