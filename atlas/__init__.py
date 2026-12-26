"""Free-flowing Latent Atlas primitives and engine (orient + maintain only).

Public names load on first use (PEP 562), so `import atlas` stays standard-library-only: the CLI
entrypoint and the MCP proxy start without paying for NumPy, SciPy or an encoder.
"""

from importlib import import_module as _import_module
from typing import Any as _Any

_EXPORTS = {
    "Atlas": "engine",
    "AtlasSnapshot": "snapshot",
    "CoreReadSession": "core_read_session",
    "Encoder": "embed",
    "FunnelTelemetry": "engine",
    "HashingEncoder": "embed",
    "LocalTransformerEncoder": "embed",
    "MaintenanceReport": "snapshot",
    "OrientationResult": "engine",
    "StaleCoreGeneration": "core_read_session",
    "Pointer": "snapshot",
    "RawUnit": "chunk",
    "chunk_bytes": "chunk",
    "default_edge_scorer": "snapshot",
    "discover_default_bge_snapshot": "embed",
    "discover_default_nomic_snapshot": "embed",
    "iter_directory_sources": "chunk",
    "tokenize_generic": "chunk",
}
# Submodules that a bare `import atlas` has always made available as attributes.
_SUBMODULES = frozenset({
    "chunk", "core_read_session", "custody", "embed", "engine", "extract", "quant", "snapshot",
    "transport",
})

__all__ = list(_EXPORTS)


def __getattr__(name: str) -> _Any:
    if name in _SUBMODULES:
        return _import_module(f"{__name__}.{name}")
    if name not in _EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(_import_module(f"{__name__}.{_EXPORTS[name]}"), name)
    globals()[name] = value  # later lookups skip this function
    return value


def __dir__() -> list[str]:
    return sorted({*globals(), *__all__, *_SUBMODULES})
