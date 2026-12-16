"""Free-flowing Latent Atlas primitives and engine (orient + maintain only)."""

from .chunk import RawUnit, chunk_bytes, iter_directory_sources, tokenize_generic
from .embed import (
    Encoder,
    HashingEncoder,
    LocalTransformerEncoder,
    discover_default_bge_snapshot,
    discover_default_nomic_snapshot,
)
from .engine import Atlas, FunnelTelemetry, OrientationResult
from .core_read_session import CoreReadSession, StaleCoreGeneration
from .moments import (
    FixedPositiveRbfMap,
    MomentForest,
    MomentSummary,
    mean_multivector_value,
)
from .snapshot import (
    AtlasSnapshot,
    MaintenanceReport,
    Pointer,
    default_edge_scorer,
)
from .wsp import (
    WspBridgeOperator,
    WspContrastiveMetric,
    WspLinearProjector,
    WspWeightPatch,
)

__all__ = [
    "Atlas",
    "AtlasSnapshot",
    "CoreReadSession",
    "Encoder",
    "FixedPositiveRbfMap",
    "FunnelTelemetry",
    "HashingEncoder",
    "LocalTransformerEncoder",
    "MaintenanceReport",
    "MomentForest",
    "MomentSummary",
    "OrientationResult",
    "StaleCoreGeneration",
    "Pointer",
    "RawUnit",
    "WspBridgeOperator",
    "WspContrastiveMetric",
    "WspLinearProjector",
    "WspWeightPatch",
    "chunk_bytes",
    "default_edge_scorer",
    "discover_default_bge_snapshot",
    "discover_default_nomic_snapshot",
    "iter_directory_sources",
    "mean_multivector_value",
    "tokenize_generic",
]
