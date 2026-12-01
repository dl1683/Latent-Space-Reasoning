"""Atlas Interpretation Layer (`A/atlas/interpret/`).

Turns strictly latent-derived region records from `A/atlas/` (for the 3-4 phrasings of one task)
into ONE clean, short (<300 words) natural-language orientation map for a downstream search harness.
"""
from __future__ import annotations

from .backends import (
    AgyInterpreter,
    DeterministicInterpreter,
    HYDROGEN_MODEL,
    InterpretationResult,
    LOCAL_QWEN_SPECS,
    LocalQwenInterpreter,
    NEON_MODEL,
    interpret_bundle,
    make_summarizer,
)
from .grade_maps import grade_maps, prepare_blind_map_items, plan_map_batches, validate_map_grades
from .prompts import INTERPRET_SYSTEM_PROMPT, build_interpret_flat_prompt, build_interpret_messages
from .records import (
    RegionEvidenceBundle,
    extract_bundle_from_atlas,
    extract_bundle_from_multi,
    extract_bundle_from_single,
)
from .render import MAX_WORDS_TARGET, audit_map, clean_model_output, count_words, deterministic_interpret

__all__ = [
    "AgyInterpreter",
    "DeterministicInterpreter",
    "HYDROGEN_MODEL",
    "INTERPRET_SYSTEM_PROMPT",
    "InterpretationResult",
    "LOCAL_QWEN_SPECS",
    "LocalQwenInterpreter",
    "MAX_WORDS_TARGET",
    "NEON_MODEL",
    "RegionEvidenceBundle",
    "audit_map",
    "build_interpret_flat_prompt",
    "build_interpret_messages",
    "clean_model_output",
    "count_words",
    "deterministic_interpret",
    "extract_bundle_from_atlas",
    "extract_bundle_from_multi",
    "extract_bundle_from_single",
    "grade_maps",
    "interpret_bundle",
    "make_summarizer",
    "plan_map_batches",
    "prepare_blind_map_items",
    "validate_map_grades",
]
