"""Atlas Map-Improvement Engine (`A/atlas/learn/`).

Builds zero-leakage loop supervision datasets from `A/e2e0/` iteration logs, fits zero-SGD
Weight-Space Programming (Arm 1) map components (query-to-region projection, region usefulness
scorer, corpus-native term selector), provides a continuous after-every-iteration refit loop
(`loop.py`), a drop-in runtime interface (`apply.py`), and gated Arm 2 training plans/code
(0.0 GPU-h until reviewed & approved).
"""
from .apply import DEFAULT_CONFIG_PATH, MapImprover
from .dataset import build_dataset, discover_episodes, load_dataset, verify_split_leakage
from .features import (
    REGION_FEATURE_NAMES,
    TERM_FEATURE_NAMES,
    EnvelopeVocabIndex,
    extract_candidate_terms,
    extract_region_features,
    get_envelope_vocab_index,
)
from .wsp import (
    LinearFeatureScorer,
    RegionProjector,
    compute_ranking_metrics,
    fit_region_projector,
    fit_region_scorer,
    fit_term_selector,
    select_diverse_terms,
    strict_argsort_desc,
)


def run_improvement_loop(*args, **kwargs):
    from .loop import run_improvement_loop as _run_improvement_loop

    return _run_improvement_loop(*args, **kwargs)

__all__ = [
    "DEFAULT_CONFIG_PATH",
    "EnvelopeVocabIndex",
    "LinearFeatureScorer",
    "MapImprover",
    "REGION_FEATURE_NAMES",
    "RegionProjector",
    "TERM_FEATURE_NAMES",
    "build_dataset",
    "compute_ranking_metrics",
    "discover_episodes",
    "extract_candidate_terms",
    "extract_region_features",
    "fit_region_projector",
    "fit_region_scorer",
    "fit_term_selector",
    "get_envelope_vocab_index",
    "load_dataset",
    "run_improvement_loop",
    "select_diverse_terms",
    "strict_argsort_desc",
    "verify_split_leakage",
]
