"""Atlas Library v1 — canonical importable persistent latent orientation map.

API:
- build(source, out_dir, ...) -> Atlas (persisted on disk, versioned with source pins)
- load(atlas_dir, ...) -> Atlas
- map(atlas_or_dir, query, k_regions=5, ...) -> OrientationMap
- open(atlas_or_dir, pointer, ...) -> OpenedSpan (verified against pinned source)
- update(atlas_or_dir, add=..., remove=...) -> Atlas (versioned latent update)
"""
from __future__ import annotations

from .core import (
    AbsenceReport,
    Atlas,
    AtlasError,
    IntegrityError,
    MultiOrientationMap,
    OpenedSpan,
    OrientationMap,
    RegionRecord,
    StalePinError,
    UnavailablePointerError,
    build,
    load,
    map_many,
    map_query,
    open_pointer,
    update,
)
from .encoders import BaseEncoder, CallableEncoder, ENCODER_SPECS, LocalHFEncoder, make_encoder
from .envelopes import DocumentEnvelope, normalize_date, sanitize_display_title
from .hierarchy import LatentHierarchy, SegmentedVectorBank

# Expose exact prompt API names cleanly while preserving `map_query` / `open_pointer` aliases.
map = map_query  # noqa: A001
open = open_pointer  # noqa: A001

__all__ = [
    "AbsenceReport",
    "Atlas",
    "AtlasError",
    "BaseEncoder",
    "CallableEncoder",
    "DocumentEnvelope",
    "ENCODER_SPECS",
    "IntegrityError",
    "LatentHierarchy",
    "LocalHFEncoder",
    "MultiOrientationMap",
    "OpenedSpan",
    "OrientationMap",
    "RegionRecord",
    "SegmentedVectorBank",
    "StalePinError",
    "UnavailablePointerError",
    "build",
    "load",
    "make_encoder",
    "map",
    "map_many",
    "map_query",
    "normalize_date",
    "open",
    "open_pointer",
    "sanitize_display_title",
    "update",
]
