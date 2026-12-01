"""Core data structures and pure-latent next-need query generators.

All persistent state and all latent-mode computations operate strictly on numeric
vectors (zero persistent strings, zero text reads inside latent modes). Exact text
enters only at readout for LLM-based follow-up modes (see ``llm.py``).
"""
from __future__ import annotations

from dataclasses import dataclass, field
import time
from typing import Any, Callable, Sequence

import numpy as np

# Four corpus-agnostic, task-agnostic perspective prompts encoded once into
# persistent latent steering vectors (zero corpus strings, zero task labels).
PERSPECTIVE_PROMPTS: tuple[tuple[str, str], ...] = (
    (
        "direct_fact",
        "Direct factual answer, exact entity, specific figure, date, identifier, or concrete requirement.",
    ),
    (
        "authority_status",
        "Governing regulation, master direction, official policy status, effective date, amendment, supersession, or withdrawal notice.",
    ),
    (
        "exceptions_conditions",
        "Exceptions, special conditions, eligibility criteria, limits, fees, turnaround time, or procedural requirements.",
    ),
    (
        "bridge_background",
        "Related organization, person, location, definition, prerequisite context, or cross-referenced source document.",
    ),
)

LATENT_MODES: frozenset[str] = frozenset({
    "flat",
    "naive_span_residual",
    "latent_residual",
    "latent_anchor_only",
    "latent_bridge",
    "latent_orth_bridge",
    "latent_dual_bank",
    "multi_interp_latent",
    "random_perspective_control",
})


@dataclass(frozen=True)
class ReadUnit:
    """One evidence unit already opened in the retrieval loop.

    For pure latent modes, ``text`` and ``source`` are never accessed (and may be
    ``None``). ``vector`` holds the unit's persisted latent representation in the
    active bank; ``late_vector`` optionally holds its contextual late-chunked vector.
    """

    index: int
    vector: np.ndarray | None = None
    text: str | None = None
    source: str | None = None
    score: float | None = None
    step: int = 1
    late_vector: np.ndarray | None = None
    tie_key: int | None = None


@dataclass(frozen=True)
class NextNeedQuery:
    """One ranked follow-up query returned by ``next_needs``."""

    rank: int
    kind: str
    query_text: str | None
    vector: np.ndarray | None
    weight: float = 1.0
    anchor_indices: tuple[int, ...] = ()
    rationale: str = ""
    bank: str = "isolated"


@dataclass(frozen=True)
class NextNeedResult:
    """Structured output and full resource metering of one ``next_needs`` call."""

    mode: str
    step: int
    queries: tuple[NextNeedQuery, ...]
    meta: dict[str, Any] = field(default_factory=dict)


def normalize_vec(x: np.ndarray, *, fallback: np.ndarray | None = None, eps: float = 1e-6) -> tuple[np.ndarray, bool]:
    """L2-normalize a 1D float32 vector with explicit near-zero fallback."""
    arr = np.asarray(x, dtype=np.float32)
    if arr.ndim != 1 or not np.isfinite(arr).all():
        raise ValueError("Expected finite 1D vector")
    n = float(np.linalg.norm(arr))
    if not np.isfinite(n) or n < eps:
        if fallback is None:
            raise ValueError("Near-zero vector with no fallback")
        fb, fb_used = normalize_vec(fallback, fallback=None, eps=eps)
        return fb, True or fb_used
    return (arr / n).astype(np.float32), False


def _validated_task_vec(task_vector: np.ndarray | None) -> np.ndarray:
    if task_vector is None:
        raise ValueError("Latent next_needs mode requires a finite 1D task_vector")
    vec, _ = normalize_vec(task_vector)
    return vec


def _validated_read_vectors(
    read_units: Sequence[ReadUnit],
    dim: int,
    *,
    use_late: bool = False,
) -> list[tuple[ReadUnit, np.ndarray]]:
    out: list[tuple[ReadUnit, np.ndarray]] = []
    for ru in read_units:
        raw = ru.late_vector if (use_late and ru.late_vector is not None) else ru.vector
        if raw is None:
            raise ValueError(f"ReadUnit {ru.index} is missing required latent vector")
        vec, _ = normalize_vec(raw)
        if vec.shape != (dim,):
            raise ValueError(f"ReadUnit {ru.index} vector dim {vec.shape} != task dim {(dim,)}")
        out.append((ru, vec))
    return out


def _tie_id(ru: ReadUnit) -> int:
    return int(ru.tie_key) if ru.tie_key is not None else int(ru.index)


def _select_anchors(
    q: np.ndarray,
    pairs: list[tuple[ReadUnit, np.ndarray]],
    k_anchors: int,
    *,
    step: int,
    dedup_cos: float = 0.92,
    recent_fraction: float = 0.5,
    allow_backfill: bool = False,
) -> list[tuple[ReadUnit, np.ndarray]]:
    """Select diverse high-salience anchor units strictly from latent scores.

    In step 2, anchors are chosen greedily in descending ``q @ z_u`` order while
    skipping near-duplicate units (``cos > dedup_cos``). In step >= 3, up to half
    the anchor slots are reserved for the most recently opened step's units (ranked
    by ``q @ z_u``) so multi-hop latent chains can advance from hop-2 discoveries.
    Tie-breaks use ``ReadUnit.tie_key`` (content-hashed unit key) when provided so
    selection is strictly invariant to physical row ordering.
    """
    if not pairs or k_anchors <= 0:
        return []
    scored = sorted(
        pairs,
        key=lambda item: (-float(q @ item[1]), item[0].step, _tie_id(item[0])),
    )

    def pick_from(candidates: list[tuple[ReadUnit, np.ndarray]], limit: int, chosen: list[tuple[ReadUnit, np.ndarray]]) -> None:
        chosen_ids = {ru.index for ru, _ in chosen}
        # First pass: respect cosine deduplication threshold.
        for ru, vec in candidates:
            if len(chosen) >= limit:
                return
            if ru.index in chosen_ids:
                continue
            if chosen and max(float(vec @ cv) for _, cv in chosen) > dedup_cos:
                continue
            chosen.append((ru, vec))
            chosen_ids.add(ru.index)

    picked: list[tuple[ReadUnit, np.ndarray]] = []
    if step >= 3:
        max_step = max(ru.step for ru, _ in pairs)
        recent_cands = [item for item in scored if item[0].step == max_step]
        n_recent = max(1, int(round(k_anchors * recent_fraction)))
        n_top = max(1, k_anchors - n_recent)
        pick_from(scored, n_top, picked)
        pick_from(recent_cands, k_anchors, picked)
        pick_from(scored, k_anchors, picked)
    else:
        pick_from(scored, k_anchors, picked)

    # Guarantee at least one anchor if candidates exist; optional backfill if requested.
    if not picked and scored:
        picked.append(scored[0])
    elif allow_backfill and len(picked) < min(k_anchors, len(scored)):
        chosen_ids = {ru.index for ru, _ in picked}
        for ru, vec in scored:
            if len(picked) >= k_anchors:
                break
            if ru.index not in chosen_ids:
                picked.append((ru, vec))
                chosen_ids.add(ru.index)
    return picked


def _damped_centroid_residual(
    q: np.ndarray,
    pairs: list[tuple[ReadUnit, np.ndarray]],
    *,
    k_cover: int = 3,
    alpha: float = 0.5,
) -> tuple[np.ndarray, tuple[int, ...], bool]:
    """Compute damped task-minus-covered residual against the top-k read centroid."""
    if not pairs:
        return q, (), False
    top = sorted(pairs, key=lambda item: (-float(q @ item[1]), _tie_id(item[0])))[:k_cover]
    mean_v = np.mean(np.stack([v for _, v in top], axis=0), axis=0)
    c, c_fb = normalize_vec(mean_v, fallback=q)
    if c_fb:
        return q, tuple(ru.index for ru, _ in top), True
    q_res_raw = q - float(alpha) * float(q @ c) * c
    q_res, fb = normalize_vec(q_res_raw, fallback=q)
    return q_res, tuple(ru.index for ru, _ in top), fb


def _gram_schmidt_residual(
    q: np.ndarray,
    pairs: list[tuple[ReadUnit, np.ndarray]],
) -> tuple[np.ndarray, tuple[int, ...], bool]:
    """Reproduce P4's naive full-span orthogonal projection q - P_span(Z_read) q."""
    if not pairs:
        return q, (), False
    basis: list[np.ndarray] = []
    for _, v in pairs:
        w = v.copy()
        for b in basis:
            w = w - float(b @ w) * b
        nw = float(np.linalg.norm(w))
        if nw > 1e-6:
            basis.append((w / nw).astype(np.float32))
    q_res = q.copy()
    for b in basis:
        q_res = q_res - float(b @ q_res) * b
    out, fb = normalize_vec(q_res, fallback=q)
    return out, tuple(ru.index for ru, _ in pairs), fb


def random_perspective_directions(dim: int, count: int = 4, seed: int = 371) -> np.ndarray:
    """Deterministic unit-norm isotropic random directions for the perspective control."""
    rng = np.random.default_rng(seed)
    mat = rng.standard_normal((count, dim)).astype(np.float32)
    mat = mat - mat.mean(axis=0, keepdims=True)
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    return (mat / np.maximum(norms, 1e-12)).astype(np.float32)


def latent_next_needs(
    read_units: Sequence[ReadUnit],
    *,
    mode: str,
    task_vector: np.ndarray,
    max_queries: int = 6,
    corpus_mean: np.ndarray | None = None,
    perspective_vectors: np.ndarray | None = None,
    step: int = 2,
    config: dict[str, Any] | None = None,
) -> NextNeedResult:
    """Generate ranked follow-up query vectors purely in latent space (zero text access)."""
    t0 = time.monotonic()
    cfg = dict(config or {})
    q = _validated_task_vec(task_vector)
    dim = q.shape[0]
    pairs = _validated_read_vectors(read_units, dim, use_late=False)
    queries: list[NextNeedQuery] = []
    fallbacks = 0

    if mode == "flat":
        queries.append(NextNeedQuery(1, "original", None, q, 1.0, (), "original task vector"))

    elif mode == "naive_span_residual":
        q_res, anc, fb = _gram_schmidt_residual(q, pairs)
        fallbacks += int(fb)
        queries.append(NextNeedQuery(1, "naive_span_residual", None, q_res, 1.0, anc, "full-span orthogonal residual"))

    elif mode == "latent_residual":
        alpha = float(cfg.get("alpha", 0.5))
        k_cover = int(cfg.get("k_cover", 3))
        q_res, anc, fb = _damped_centroid_residual(q, pairs, k_cover=k_cover, alpha=alpha)
        fallbacks += int(fb)
        queries.append(NextNeedQuery(1, "latent_residual", None, q_res, 1.0, anc, "damped centroid residual"))

    elif mode == "latent_anchor_only":
        include_q = bool(cfg.get("include_q", True))
        dedup_cos = float(cfg.get("dedup_cos", 0.92))
        n_slots = max(1, max_queries - (1 if include_q else 0))
        if include_q:
            queries.append(NextNeedQuery(1, "original", None, q, 1.0, (), "task anchor"))
        anchors = _select_anchors(q, pairs, n_slots, step=step, dedup_cos=dedup_cos)
        for ru, zv in anchors:
            queries.append(NextNeedQuery(len(queries) + 1, "latent_anchor", None, zv, 1.0, (ru.index,), "direct anchor follow"))
        if not queries:
            queries.append(NextNeedQuery(1, "original", None, q, 1.0, (), "empty-read fallback"))

    elif mode == "latent_bridge":
        alpha = float(cfg.get("alpha", 0.5))
        eta = float(cfg.get("eta", 0.7))
        k_cover = int(cfg.get("k_cover", 3))
        dedup_cos = float(cfg.get("dedup_cos", 0.92))
        include_q = bool(cfg.get("include_q", True))
        include_res = bool(cfg.get("include_res", True))
        if not pairs:
            queries.append(NextNeedQuery(1, "original", None, q, 1.0, (), "empty-read fallback"))
        else:
            q_res, cov_ids, fb = _damped_centroid_residual(q, pairs, k_cover=k_cover, alpha=alpha)
            fallbacks += int(fb)
            if include_q:
                queries.append(NextNeedQuery(len(queries) + 1, "original", None, q, 1.0, (), "original task anchor"))
            if include_res and len(queries) < max_queries:
                queries.append(NextNeedQuery(len(queries) + 1, "latent_residual", None, q_res, 1.0, cov_ids, "task-minus-covered residual"))
            n_anc = max(0, max_queries - len(queries))
            anchors = _select_anchors(q, pairs, n_anc, step=step, dedup_cos=dedup_cos)
            for ru, zv in anchors:
                qv, qfb = normalize_vec((1.0 - eta) * q_res + eta * zv, fallback=zv)
                fallbacks += int(qfb)
                queries.append(NextNeedQuery(len(queries) + 1, "latent_bridge", None, qv, 1.0, (ru.index,), "residual+anchor bridge"))

    elif mode == "latent_orth_bridge":
        # Rotation-invariant orthogonal symmetric-difference bridge: removes mutual
        # overlap from both q and corpus-centered z_u, then combines remaining q with novel z_u.
        alpha = float(cfg.get("alpha", 0.7))
        beta = float(cfg.get("beta", 0.7))
        eta = float(cfg.get("eta", 0.65))
        dedup_cos = float(cfg.get("dedup_cos", 0.92))
        include_q = bool(cfg.get("include_q", True))
        mu = np.zeros(dim, dtype=np.float32) if corpus_mean is None else np.asarray(corpus_mean, dtype=np.float32)
        if mu.shape != (dim,) or not np.isfinite(mu).all():
            raise ValueError("Invalid corpus_mean shape or finiteness")
        if not pairs:
            queries.append(NextNeedQuery(1, "original", None, q, 1.0, (), "empty-read fallback"))
        else:
            qc, qcfb = normalize_vec(q - mu, fallback=q)
            fallbacks += int(qcfb)
            if include_q:
                queries.append(NextNeedQuery(1, "original", None, q, 1.0, (), "original task anchor"))
            n_anc = max(0, max_queries - len(queries))
            anchors = _select_anchors(q, pairs, n_anc, step=step, dedup_cos=dedup_cos)
            for ru, zv in anchors:
                zc, zcfb = normalize_vec(zv - mu, fallback=zv)
                q_rem, rfb = normalize_vec(q - alpha * float(q @ zv) * zv, fallback=q)
                b_new, bfb = normalize_vec(zc - beta * float(zc @ qc) * qc, fallback=zc)
                qv, qfb = normalize_vec((1.0 - eta) * q_rem + eta * b_new, fallback=zv)
                fallbacks += int(zcfb) + int(rfb) + int(bfb) + int(qfb)
                queries.append(NextNeedQuery(len(queries) + 1, "latent_orth_bridge", None, qv, 1.0, (ru.index,), "orthogonal bridge extrapolation"))

    elif mode == "latent_dual_bank":
        # Explicitly dual-bank: uses both isolated and P10 late-chunked latent banks.
        alpha = float(cfg.get("alpha", 0.5))
        eta = float(cfg.get("eta", 0.7))
        k_cover = int(cfg.get("k_cover", 3))
        dedup_cos = float(cfg.get("dedup_cos", 0.92))
        if not pairs:
            queries.append(NextNeedQuery(1, "original", None, q, 1.0, (), "isolated task anchor", bank="isolated"))
            if max_queries >= 2:
                queries.append(NextNeedQuery(2, "original_late", None, q, 1.0, (), "late task anchor", bank="late"))
        else:
            late_pairs = _validated_read_vectors(read_units, dim, use_late=True)
            late_by_idx = {ru.index: lv for ru, lv in late_pairs}
            q_res, cov_ids, fb = _damped_centroid_residual(q, pairs, k_cover=k_cover, alpha=alpha)
            fallbacks += int(fb)
            queries.append(NextNeedQuery(1, "original", None, q, 1.0, (), "isolated task anchor", bank="isolated"))
            if max_queries >= 2:
                queries.append(NextNeedQuery(2, "original_late", None, q, 1.0, (), "late task anchor", bank="late"))
            if max_queries >= 3:
                queries.append(NextNeedQuery(3, "latent_residual", None, q_res, 1.0, cov_ids, "isolated residual", bank="isolated"))
            n_rem = max(0, max_queries - len(queries))
            anchors = _select_anchors(q, pairs, n_rem, step=step, dedup_cos=dedup_cos)
            for idx_a, (ru, zv) in enumerate(anchors):
                lv = late_by_idx[ru.index]
                # Alternate isolated residual-bridge and late contextual-bridge slots.
                if idx_a % 2 == 0:
                    qv, qfb = normalize_vec((1.0 - eta) * q_res + eta * zv, fallback=zv)
                    fallbacks += int(qfb)
                    queries.append(NextNeedQuery(len(queries) + 1, "latent_bridge", None, qv, 1.0, (ru.index,), "isolated bridge", bank="isolated"))
                else:
                    qv, qfb = normalize_vec((1.0 - eta) * q_res + eta * lv, fallback=lv)
                    fallbacks += int(qfb)
                    queries.append(NextNeedQuery(len(queries) + 1, "latent_late_bridge", None, qv, 1.0, (ru.index,), "late contextual bridge", bank="late"))

    elif mode in ("multi_interp_latent", "random_perspective_control"):
        lam = float(cfg.get("lam", 0.25))
        queries.append(NextNeedQuery(1, "original", None, q, 1.0, (), "original task vector"))
        if mode == "random_perspective_control":
            seed = int(cfg.get("seed", 371))
            n_persp = max(1, max_queries - 1)
            dirs = random_perspective_directions(dim, count=n_persp, seed=seed)
            labels = [f"random_dir_{i+1}" for i in range(n_persp)]
        else:
            if perspective_vectors is None:
                raise ValueError("multi_interp_latent requires pre-encoded perspective_vectors")
            pmat = np.asarray(perspective_vectors, dtype=np.float32)
            if pmat.ndim != 2 or pmat.shape[1] != dim or not np.isfinite(pmat).all():
                raise ValueError("Invalid perspective_vectors shape or finiteness")
            centered = pmat - pmat.mean(axis=0, keepdims=True)
            dirs = np.stack([normalize_vec(row, fallback=row)[0] for row in centered], axis=0)
            labels = [name for name, _ in PERSPECTIVE_PROMPTS[: len(dirs)]]
        for label, dvec in zip(labels, dirs, strict=True):
            if len(queries) >= max_queries:
                break
            qv, qfb = normalize_vec(q + lam * dvec, fallback=q)
            fallbacks += int(qfb)
            queries.append(NextNeedQuery(len(queries) + 1, mode, None, qv, 1.0, (), f"steered:{label}"))

    else:
        raise ValueError(f"Unknown latent mode: {mode!r}")

    return NextNeedResult(
        mode=mode,
        step=step,
        queries=tuple(queries[:max_queries]),
        meta={
            "used_text": False,
            "num_read_units": len(read_units),
            "num_queries": min(len(queries), max_queries),
            "residual_fallbacks": fallbacks,
            "llm_calls": 0,
            "llm_input_tokens": 0,
            "llm_output_tokens": 0,
            "llm_cost_usd": 0.0,
            "encode_calls": 0,
            "wall_s": time.monotonic() - t0,
        },
    )
