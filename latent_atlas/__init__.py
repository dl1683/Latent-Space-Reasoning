"""Local, source-addressed latent corpus memory prototype."""

from .atlas import (
    AtlasSnapshot,
    DetailRef,
    ICAEAtlas,
    Source,
    SourceManifest,
    SourceVersionError,
    load_pretrained_atlas,
    open_pointer,
)

__all__ = [
    "AtlasSnapshot",
    "DetailRef",
    "ICAEAtlas",
    "Source",
    "SourceManifest",
    "SourceVersionError",
    "load_pretrained_atlas",
    "open_pointer",
]
