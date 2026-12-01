"""Full ICICI persistent latent atlas — standalone module ready for A/atlas/ absorption and A/e2e0/ import."""
from .atlas import ICICIAtlas
from .custody import CustodyStore
from .ingest import BGEQueryEncoder
from .schema import DEFAULT_ATLAS_DIR, ENC_FULL_ROOT, ICICI_CORPUS_ROOT
from .state import LatentAtlasState

build = ICICIAtlas.build
load = ICICIAtlas.load

__all__ = [
    "BGEQueryEncoder",
    "CustodyStore",
    "DEFAULT_ATLAS_DIR",
    "ENC_FULL_ROOT",
    "ICICIAtlas",
    "ICICI_CORPUS_ROOT",
    "LatentAtlasState",
    "build",
    "load",
]
