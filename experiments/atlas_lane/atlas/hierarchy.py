"""Purely latent multi-scale region hierarchy and vector descriptors for Atlas v1.

All clustering, region scoring, exemplar selection, corpus calibration, and incremental
updates operate strictly on L2-normalized unit vectors (zero raw text or symbolic lookup).
"""
from __future__ import annotations

from dataclasses import dataclass
import io
import math
from pathlib import Path
from typing import Any, Iterator, Sequence

import numpy as np

from .encoders import l2_normalize_np
from .safety import atomic_write_npz, check_ram_guard

DEFAULT_SEED = 20261201
CHUNK_SIZE = 65_536
MAX_EXEMPLARS_PER_REGION = 6
MAX_K_FINE = 32_767


class SegmentedVectorBank:
    """Read-only view over a sequence of immutable float16/float32 .npy vector segments."""

    def __init__(self, segments: Sequence[np.ndarray], dim: int) -> None:
        self.segments = list(segments)
        self.dim = int(dim)
        self._closed = False
        offsets = [0]
        for seg in self.segments:
            if seg.ndim != 2 or seg.shape[1] != self.dim:
                raise ValueError(f"Segment shape {seg.shape} does not match dim={self.dim}")
            offsets.append(offsets[-1] + int(seg.shape[0]))
        self.offsets = np.asarray(offsets, dtype=np.int64)
        self.total_rows = int(offsets[-1])

    def _require_open(self) -> None:
        if self._closed:
            raise RuntimeError("SegmentedVectorBank is closed")

    @classmethod
    def from_paths(cls, paths: Sequence[Path], dim: int) -> "SegmentedVectorBank":
        segs = [np.load(p, mmap_mode="r", allow_pickle=False) for p in paths]
        return cls(segs, dim=dim)

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        for seg in self.segments:
            mm = getattr(seg, "_mmap", None)
            if mm is not None:
                try:
                    mm.close()
                except Exception:
                    pass
        self.segments.clear()

    def __len__(self) -> int:
        return self.total_rows

    def iter_chunks(self, chunk_size: int = CHUNK_SIZE) -> Iterator[tuple[int, int, np.ndarray]]:
        self._require_open()
        for seg_idx, seg in enumerate(self.segments):
            base = int(self.offsets[seg_idx])
            n = int(seg.shape[0])
            for local_start in range(0, n, chunk_size):
                local_end = min(n, local_start + chunk_size)
                block = np.asarray(seg[local_start:local_end], dtype=np.float32)
                yield base + local_start, base + local_end, block

    def take_rows(self, indices: np.ndarray) -> np.ndarray:
        self._require_open()
        idx = np.asarray(indices, dtype=np.int64)
        if idx.size == 0:
            return np.zeros((0, self.dim), dtype=np.float32)
        if int(idx.min()) < 0 or int(idx.max()) >= self.total_rows:
            raise IndexError(
                f"Unit row index out of bounds [0, {self.total_rows}): [{int(idx.min())}, {int(idx.max())}]"
            )
        if len(self.segments) == 1:
            return np.asarray(self.segments[0][idx], dtype=np.float32)
        out = np.empty((idx.size, self.dim), dtype=np.float32)
        for seg_idx, seg in enumerate(self.segments):
            lo = int(self.offsets[seg_idx])
            hi = int(self.offsets[seg_idx + 1])
            mask = (idx >= lo) & (idx < hi)
            if mask.any():
                out[mask] = np.asarray(seg[idx[mask] - lo], dtype=np.float32)
        return out

    def dot_rows(self, indices: np.ndarray, query: np.ndarray, *, chunk_size: int = CHUNK_SIZE) -> np.ndarray:
        """Compute exact dot products for a sorted or unsorted subset of unit indices."""
        self._require_open()
        idx = np.asarray(indices, dtype=np.int64)
        if idx.size == 0:
            return np.zeros((0,), dtype=np.float32)
        q = np.asarray(query, dtype=np.float32).reshape(self.dim)
        if idx.size <= chunk_size:
            return self.take_rows(idx) @ q
        out = np.empty(idx.size, dtype=np.float32)
        for start in range(0, idx.size, chunk_size):
            end = min(idx.size, start + chunk_size)
            out[start:end] = self.take_rows(idx[start:end]) @ q
        return out

    def dot_all(self, query: np.ndarray, *, chunk_size: int = CHUNK_SIZE) -> np.ndarray:
        self._require_open()
        q = np.asarray(query, dtype=np.float32).reshape(self.dim)
        out = np.empty(self.total_rows, dtype=np.float32)
        for g_start, g_end, block in self.iter_chunks(chunk_size):
            out[g_start:g_end] = block @ q
        return out


@dataclass
class LatentHierarchy:
    """Persistent numerical multi-scale region state + corpus calibration."""

    dim: int
    k_fine: int
    k_coarse: int
    # Fine scale (Level 0)
    fine_centroids: np.ndarray      # (K_fine, d) float32 unit vectors (zeros if empty)
    fine_sum: np.ndarray            # (K_fine, d) float64 unnormalized vector sums for exact updates
    fine_counts: np.ndarray         # (K_fine,) int64 active unit counts
    fine_cohesion: np.ndarray       # (K_fine,) float32 mean resultant length in [0, 1]
    fine_dispersion: np.ndarray     # (K_fine,) float32 spherical std sqrt(1 - cohesion^2)
    fine_std_cos: np.ndarray        # (K_fine,) float32 std of unit cosines to centroid
    fine_min_cos: np.ndarray        # (K_fine,) float32 minimum cosine in region (radius bound)
    fine_medoids: np.ndarray        # (K_fine,) int32 best unit idx (-1 if empty)
    fine_exemplars: np.ndarray      # (K_fine, M) int32 diverse exemplar unit indices (-1 padded)
    fine_novelty: np.ndarray        # (K_fine,) float32 1 - dot(centroid, corpus_centroid)
    fine_siblings: np.ndarray       # (K_fine, 3) int32 nearest other fine regions (-1 padded)
    fine_sibling_cos: np.ndarray    # (K_fine, 3) float32 cosine to nearest siblings
    fine_to_coarse: np.ndarray      # (K_fine,) int32 parent coarse region id
    # Coarse scale (Level 1)
    coarse_centroids: np.ndarray    # (K_coarse, d) float32 unit vectors
    coarse_sum: np.ndarray          # (K_coarse, d) float64 unnormalized sums
    coarse_counts: np.ndarray       # (K_coarse,) int64 active unit counts
    coarse_cohesion: np.ndarray     # (K_coarse,) float32
    coarse_dispersion: np.ndarray   # (K_coarse,) float32
    # Corpus level (Level 2) + calibration quantiles for absence detection
    corpus_centroid: np.ndarray     # (d,) float32
    corpus_dispersion: float
    calibration: dict[str, float]   # bg_mean, bg_std, bg_p50, bg_p90, bg_p95, bg_p99, nn_p05, nn_p10, nn_p25, nn_p50
    # Unit & document latent tables
    doc_vecs: np.ndarray            # (D, d) float16 unit-normalized doc means (zeros if excluded)
    doc_cohesion: np.ndarray        # (D,) float32
    doc_active: np.ndarray          # (D,) bool (False for excluded or withdrawn)
    doc_excluded: np.ndarray        # (D,) bool (True for permanently safety-excluded docs)
    doc_primary_region: np.ndarray  # (D,) int32 (-1 if inactive)
    unit_fine_id: np.ndarray        # (N,) int16 (-1 if inactive/excluded)
    # CSR index of active unit IDs grouped by fine region for O(|candidate_regions|) fast hierarchical scan
    region_unit_offsets: np.ndarray  # (K_fine + 1,) int64
    region_unit_ids: np.ndarray      # (N_active,) int32

    def save(self, path: Path) -> None:
        cal_keys = np.asarray(sorted(self.calibration.keys()), dtype="U32")
        cal_vals = np.asarray([float(self.calibration[k]) for k in cal_keys], dtype=np.float64)
        atomic_write_npz(
            path,
            dim=np.int32(self.dim),
            k_fine=np.int32(self.k_fine),
            k_coarse=np.int32(self.k_coarse),
            fine_centroids=self.fine_centroids.astype(np.float32),
            fine_sum=self.fine_sum.astype(np.float64),
            fine_counts=self.fine_counts.astype(np.int64),
            fine_cohesion=self.fine_cohesion.astype(np.float32),
            fine_dispersion=self.fine_dispersion.astype(np.float32),
            fine_std_cos=self.fine_std_cos.astype(np.float32),
            fine_min_cos=self.fine_min_cos.astype(np.float32),
            fine_medoids=self.fine_medoids.astype(np.int32),
            fine_exemplars=self.fine_exemplars.astype(np.int32),
            fine_novelty=self.fine_novelty.astype(np.float32),
            fine_siblings=self.fine_siblings.astype(np.int32),
            fine_sibling_cos=self.fine_sibling_cos.astype(np.float32),
            fine_to_coarse=self.fine_to_coarse.astype(np.int32),
            coarse_centroids=self.coarse_centroids.astype(np.float32),
            coarse_sum=self.coarse_sum.astype(np.float64),
            coarse_counts=self.coarse_counts.astype(np.int64),
            coarse_cohesion=self.coarse_cohesion.astype(np.float32),
            coarse_dispersion=self.coarse_dispersion.astype(np.float32),
            corpus_centroid=self.corpus_centroid.astype(np.float32),
            corpus_dispersion=np.float32(self.corpus_dispersion),
            cal_keys=cal_keys,
            cal_vals=cal_vals,
            doc_vecs=self.doc_vecs.astype(np.float16),
            doc_cohesion=self.doc_cohesion.astype(np.float32),
            doc_active=self.doc_active.astype(bool),
            doc_excluded=self.doc_excluded.astype(bool),
            doc_primary_region=self.doc_primary_region.astype(np.int32),
            unit_fine_id=self.unit_fine_id.astype(np.int16),
            region_unit_offsets=self.region_unit_offsets.astype(np.int64),
            region_unit_ids=self.region_unit_ids.astype(np.int32),
        )

    @classmethod
    def _from_npz(cls, z: Any) -> "LatentHierarchy":
        cal_keys = z["cal_keys"].tolist()
        cal_vals = z["cal_vals"].tolist()
        calibration = {str(k): float(v) for k, v in zip(cal_keys, cal_vals, strict=True)}
        return cls(
            dim=int(z["dim"]),
            k_fine=int(z["k_fine"]),
            k_coarse=int(z["k_coarse"]),
            fine_centroids=z["fine_centroids"],
            fine_sum=z["fine_sum"],
            fine_counts=z["fine_counts"],
            fine_cohesion=z["fine_cohesion"],
            fine_dispersion=z["fine_dispersion"],
            fine_std_cos=z["fine_std_cos"],
            fine_min_cos=z["fine_min_cos"],
            fine_medoids=z["fine_medoids"],
            fine_exemplars=z["fine_exemplars"],
            fine_novelty=z["fine_novelty"],
            fine_siblings=z["fine_siblings"],
            fine_sibling_cos=z["fine_sibling_cos"],
            fine_to_coarse=z["fine_to_coarse"],
            coarse_centroids=z["coarse_centroids"],
            coarse_sum=z["coarse_sum"],
            coarse_counts=z["coarse_counts"],
            coarse_cohesion=z["coarse_cohesion"],
            coarse_dispersion=z["coarse_dispersion"],
            corpus_centroid=z["corpus_centroid"],
            corpus_dispersion=float(z["corpus_dispersion"]),
            calibration=calibration,
            doc_vecs=z["doc_vecs"],
            doc_cohesion=z["doc_cohesion"],
            doc_active=z["doc_active"],
            doc_excluded=z["doc_excluded"],
            doc_primary_region=z["doc_primary_region"],
            unit_fine_id=z["unit_fine_id"],
            region_unit_offsets=z["region_unit_offsets"],
            region_unit_ids=z["region_unit_ids"],
        )

    @classmethod
    def load(cls, path: Path) -> "LatentHierarchy":
        with np.load(path, allow_pickle=False) as z:
            return cls._from_npz(z)

    @classmethod
    def load_bytes(cls, raw: bytes) -> "LatentHierarchy":
        with np.load(io.BytesIO(raw), allow_pickle=False) as z:
            return cls._from_npz(z)

    def region_units(self, region_id: int) -> np.ndarray:
        lo = int(self.region_unit_offsets[region_id])
        hi = int(self.region_unit_offsets[region_id + 1])
        return self.region_unit_ids[lo:hi]


def choose_hierarchy_sizes(n_active_units: int, n_active_docs: int) -> tuple[int, int]:
    """Choose sensible (k_fine, k_coarse) for corpora from 10 to 5M+ units."""
    if n_active_units <= 0:
        return 1, 1
    if n_active_units <= 6:
        k_fine = max(1, min(n_active_units, 3))
        return k_fine, 1
    scale_base = min(n_active_units, max(n_active_docs * 8, 16))
    k_fine = int(round(1.2 * math.sqrt(scale_base)))
    k_fine = max(4, min(256, k_fine, max(2, n_active_units // 3)))
    if k_fine <= 3:
        k_coarse = 1
    else:
        k_coarse = max(2, min(32, int(round(1.4 * math.sqrt(k_fine))), k_fine // 2))
    return k_fine, k_coarse


def spherical_kmeans(
    vectors: np.ndarray,
    k: int,
    *,
    weights: np.ndarray | None = None,
    n_iter: int = 15,
    seed: int = DEFAULT_SEED,
) -> tuple[np.ndarray, np.ndarray]:
    """Deterministic spherical k-means++ on L2-normalized float32 vectors."""
    X = l2_normalize_np(np.asarray(vectors, dtype=np.float32))
    n, d = X.shape
    if n == 0:
        return np.zeros((0, d), dtype=np.float32), np.zeros((0,), dtype=np.int32)
    k = max(1, min(int(k), n))
    rng = np.random.default_rng(seed)
    w = None if weights is None else np.asarray(weights, dtype=np.float64)

    # Spherical k-means++ seeding (distance = 1 - cos).
    first = int(np.argmax(w)) if w is not None else int(rng.integers(0, n))
    centers = np.empty((k, d), dtype=np.float32)
    centers[0] = X[first]
    max_sim = X @ centers[0]
    for ci in range(1, k):
        dist = np.maximum(0.0, 1.0 - max_sim.astype(np.float64))
        if w is not None:
            dist = dist * w
        total = float(dist.sum())
        if total <= 1e-12:
            # All remaining points coincide with existing centers; pick a deterministic distinct index.
            cand = ci % n
        else:
            probs = dist / total
            cand = int(rng.choice(n, p=probs))
        centers[ci] = X[cand]
        sim_new = X @ centers[ci]
        max_sim = np.maximum(max_sim, sim_new)

    labels = np.zeros(n, dtype=np.int32)
    for _ in range(n_iter):
        # Compute argmax in blocks to cap peak RAM when n is large.
        new_labels = np.empty(n, dtype=np.int32)
        for s in range(0, n, 16_384):
            e = min(n, s + 16_384)
            new_labels[s:e] = (X[s:e] @ centers.T).argmax(axis=1)
        if np.array_equal(new_labels, labels) and _ > 0:
            break
        labels = new_labels
        sums = np.zeros((k, d), dtype=np.float64)
        if w is None:
            _scatter_add_rows(sums, labels, X)
        else:
            _scatter_add_rows(sums, labels, X * w[:, None])
        norms = np.linalg.norm(sums, axis=1)
        non_empty = norms > 1e-12
        if not non_empty.any():
            raise ValueError("All spherical k-means clusters collapsed to zero norm")
        centers[non_empty] = (sums[non_empty] / norms[non_empty, None]).astype(np.float32)
        if not non_empty.all():
            # Re-seed any empty cluster to the worst-covered point.
            sims = np.empty(n, dtype=np.float32)
            for s in range(0, n, 16_384):
                e = min(n, s + 16_384)
                sims[s:e] = (X[s:e] @ centers[non_empty].T).max(axis=1)
            empty_ids = np.flatnonzero(~non_empty)
            worst_order = np.argsort(sims)
            for j, eid in enumerate(empty_ids):
                centers[eid] = X[worst_order[j % n]]
    # Final assignment pass so returned labels match the final centroids exactly.
    for s in range(0, n, 16_384):
        e = min(n, s + 16_384)
        labels[s:e] = (X[s:e] @ centers.T).argmax(axis=1)
    return centers, labels


def _build_region_csr(unit_fine_id: np.ndarray, k_fine: int) -> tuple[np.ndarray, np.ndarray]:
    active_units = np.flatnonzero(unit_fine_id >= 0).astype(np.int32)
    if active_units.size == 0:
        return np.zeros(k_fine + 1, dtype=np.int64), np.zeros(0, dtype=np.int32)
    rids = unit_fine_id[active_units].astype(np.int32)
    order = np.argsort(rids, kind="stable")
    sorted_units = active_units[order]
    counts = np.bincount(rids, minlength=k_fine).astype(np.int64)
    offsets = np.zeros(k_fine + 1, dtype=np.int64)
    np.cumsum(counts, out=offsets[1:])
    return offsets, sorted_units


def _compute_sibling_table(
    fine_centroids: np.ndarray, fine_counts: np.ndarray, top_m: int = 3
) -> tuple[np.ndarray, np.ndarray]:
    k = len(fine_centroids)
    sibs = np.full((k, top_m), -1, dtype=np.int32)
    scos = np.full((k, top_m), -1.0, dtype=np.float32)
    if k <= 1:
        return sibs, scos
    sim = fine_centroids @ fine_centroids.T
    empty = fine_counts <= 0
    sim[empty, :] = -2.0
    sim[:, empty] = -2.0
    np.fill_diagonal(sim, -2.0)
    for r in range(k):
        if empty[r]:
            continue
        order = np.argsort(-sim[r], kind="stable")
        valid = [int(o) for o in order if sim[r, o] > -1.5][:top_m]
        for j, o in enumerate(valid):
            sibs[r, j] = o
            scos[r, j] = float(sim[r, o])
    return sibs, scos


def _scatter_add_rows(target: np.ndarray, keys: np.ndarray, values: np.ndarray) -> None:
    """Fast vectorized scatter-add into 2D float64 `target` (~50x faster than np.add.at on 2D arrays)."""
    if len(keys) == 0:
        return
    if len(keys) > 1 and bool((keys[1:] < keys[:-1]).any()):
        order = np.argsort(keys, kind="mergesort")
        keys_s = keys[order]
        vals_s = values[order]
    else:
        keys_s = keys
        vals_s = values
    change = np.flatnonzero(keys_s[1:] != keys_s[:-1]) + 1
    starts = np.concatenate(([0], change))
    uniq_keys = keys_s[starts]
    target[uniq_keys] += np.add.reduceat(vals_s.astype(np.float64, copy=False), starts, axis=0)


def _compute_calibration(
    sample_vecs: np.ndarray,
    sample_docs: np.ndarray,
    seed: int = DEFAULT_SEED,
) -> dict[str, float]:
    """Estimate encoder+corpus background and nearest-neighbor cosine quantiles for absence detection."""
    n = len(sample_vecs)
    if n < 4:
        return {
            "bg_mean": 0.35, "bg_std": 0.10, "bg_p50": 0.35,
            "bg_p90": 0.50, "bg_p95": 0.55, "bg_p99": 0.65,
            "nn_p05": 0.45, "nn_p10": 0.50, "nn_p25": 0.60, "nn_p50": 0.72,
        }
    rng = np.random.default_rng(seed + 17)
    m = min(n, 2048)
    idx = rng.choice(n, size=m, replace=False) if n > m else np.arange(n)
    S = l2_normalize_np(sample_vecs[idx])
    docs = sample_docs[idx]
    gram = S @ S.T
    np.fill_diagonal(gram, -2.0)
    # Background: upper triangle off-diagonal random pairs from distinct documents if available.
    tri_i, tri_j = np.triu_indices(m, k=1)
    pair_sims = gram[tri_i, tri_j]
    diff_doc = docs[tri_i] != docs[tri_j]
    bg = pair_sims[diff_doc] if int(diff_doc.sum()) >= 64 else pair_sims
    # Nearest neighbor (prefer cross-document if available, else nearest other unit).
    nn_gram = gram.copy()
    if len(set(docs.tolist())) > 1:
        same_doc_mask = docs[:, None] == docs[None, :]
        nn_gram[same_doc_mask] = -2.0
    nn_scores = nn_gram.max(axis=1)
    nn_scores = nn_scores[nn_scores > -1.5]
    if nn_scores.size == 0:
        nn_scores = gram.max(axis=1)
    return {
        "bg_mean": float(np.mean(bg)),
        "bg_std": float(max(np.std(bg), 1e-4)),
        "bg_p50": float(np.quantile(bg, 0.50)),
        "bg_p90": float(np.quantile(bg, 0.90)),
        "bg_p95": float(np.quantile(bg, 0.95)),
        "bg_p99": float(np.quantile(bg, 0.99)),
        "nn_p05": float(np.quantile(nn_scores, 0.05)),
        "nn_p10": float(np.quantile(nn_scores, 0.10)),
        "nn_p25": float(np.quantile(nn_scores, 0.25)),
        "nn_p50": float(np.quantile(nn_scores, 0.50)),
    }


def build_hierarchy(
    bank: SegmentedVectorBank,
    unit_doc_idx: np.ndarray,
    doc_unit_starts: np.ndarray,
    doc_unit_ends: np.ndarray,
    doc_active: np.ndarray,
    doc_excluded: np.ndarray,
    *,
    k_fine: int | None = None,
    k_coarse: int | None = None,
    seed: int = DEFAULT_SEED,
) -> LatentHierarchy:
    """Build the persistent multi-scale latent region hierarchy in streaming passes."""
    check_ram_guard()
    n_units = len(bank)
    dim = bank.dim
    n_docs = len(doc_active)
    unit_doc_idx = np.asarray(unit_doc_idx, dtype=np.int32)
    doc_active = np.asarray(doc_active, dtype=bool)
    doc_excluded = np.asarray(doc_excluded, dtype=bool)
    if len(unit_doc_idx) != n_units:
        raise ValueError(f"unit_doc_idx length {len(unit_doc_idx)} != vector bank rows {n_units}")

    # Pass 1: compute document latent mean vectors (and cohesion) + collect stratified sample.
    doc_sums = np.zeros((n_docs, dim), dtype=np.float64)
    doc_counts = np.zeros(n_docs, dtype=np.int64)
    active_unit_total = 0
    for d in range(n_docs):
        if doc_active[d]:
            active_unit_total += int(doc_unit_ends[d] - doc_unit_starts[d])
    n_active_docs = int(doc_active.sum())

    target_sample = min(active_unit_total, 40_000)
    sample_stride = max(1, active_unit_total // max(1, target_sample))
    sample_vecs_list: list[np.ndarray] = []
    sample_docs_list: list[np.ndarray] = []
    seen_active = 0

    for g_start, g_end, block in bank.iter_chunks(CHUNK_SIZE):
        check_ram_guard()
        d_ids = unit_doc_idx[g_start:g_end]
        non_excl = ~doc_excluded[d_ids]
        if not non_excl.any():
            continue
        # Accumulate doc sums for all non-excluded docs (so withdrawn docs still retain doc_vecs if needed).
        if non_excl.all():
            _scatter_add_rows(doc_sums, d_ids, block)
            doc_counts += np.bincount(d_ids, minlength=n_docs)
        else:
            d_ne = d_ids[non_excl]
            _scatter_add_rows(doc_sums, d_ne, block[non_excl])
            doc_counts += np.bincount(d_ne, minlength=n_docs)

        act_mask = doc_active[d_ids]
        if act_mask.any():
            act_local = np.flatnonzero(act_mask)
            n_act = act_local.size
            offset = (sample_stride - (seen_active % sample_stride)) % sample_stride
            pick = act_local[offset::sample_stride]
            if pick.size:
                sample_vecs_list.append(block[pick])
                sample_docs_list.append(d_ids[pick])
            seen_active += n_act

    doc_norms = np.linalg.norm(doc_sums, axis=1)
    doc_vecs_f32 = np.zeros((n_docs, dim), dtype=np.float32)
    doc_cohesion = np.zeros(n_docs, dtype=np.float32)
    has_vecs = (doc_counts > 0) & (doc_norms > 1e-12) & (~doc_excluded)
    doc_vecs_f32[has_vecs] = (doc_sums[has_vecs] / doc_norms[has_vecs, None]).astype(np.float32)
    doc_cohesion[has_vecs] = (doc_norms[has_vecs] / doc_counts[has_vecs]).astype(np.float32)

    auto_fine, auto_coarse = choose_hierarchy_sizes(active_unit_total, n_active_docs)
    if k_fine is not None and (int(k_fine) < 1 or int(k_fine) > MAX_K_FINE):
        raise ValueError(f"k_fine must be in [1, {MAX_K_FINE}], got {k_fine}")
    if k_coarse is not None and int(k_coarse) < 1:
        raise ValueError(f"k_coarse must be >= 1, got {k_coarse}")
    k_f = auto_fine if k_fine is None else max(1, min(int(k_fine), MAX_K_FINE, max(1, active_unit_total)))
    k_c = auto_coarse if k_coarse is None else max(1, min(int(k_coarse), k_f))

    if active_unit_total == 0:
        return LatentHierarchy(
            dim=dim,
            k_fine=1,
            k_coarse=1,
            fine_centroids=np.zeros((1, dim), dtype=np.float32),
            fine_sum=np.zeros((1, dim), dtype=np.float64),
            fine_counts=np.zeros((1,), dtype=np.int64),
            fine_cohesion=np.zeros((1,), dtype=np.float32),
            fine_dispersion=np.ones((1,), dtype=np.float32),
            fine_std_cos=np.zeros((1,), dtype=np.float32),
            fine_min_cos=np.zeros((1,), dtype=np.float32),
            fine_medoids=np.full((1,), -1, dtype=np.int32),
            fine_exemplars=np.full((1, MAX_EXEMPLARS_PER_REGION), -1, dtype=np.int32),
            fine_novelty=np.zeros((1,), dtype=np.float32),
            fine_siblings=np.full((1, 3), -1, dtype=np.int32),
            fine_sibling_cos=np.full((1, 3), -1.0, dtype=np.float32),
            fine_to_coarse=np.zeros((1,), dtype=np.int32),
            coarse_centroids=np.zeros((1, dim), dtype=np.float32),
            coarse_sum=np.zeros((1, dim), dtype=np.float64),
            coarse_counts=np.zeros((1,), dtype=np.int64),
            coarse_cohesion=np.zeros((1,), dtype=np.float32),
            coarse_dispersion=np.ones((1,), dtype=np.float32),
            corpus_centroid=np.zeros((dim,), dtype=np.float32),
            corpus_dispersion=1.0,
            calibration=_compute_calibration(np.zeros((0, dim), dtype=np.float32), np.zeros((0,), dtype=np.int32), seed),
            doc_vecs=doc_vecs_f32.astype(np.float16),
            doc_cohesion=doc_cohesion,
            doc_active=doc_active,
            doc_excluded=doc_excluded,
            doc_primary_region=np.full((n_docs,), -1, dtype=np.int32),
            unit_fine_id=np.full((n_units,), -1, dtype=np.int16),
            region_unit_offsets=np.zeros((2,), dtype=np.int64),
            region_unit_ids=np.zeros((0,), dtype=np.int32),
        )

    sample_vecs = np.concatenate(sample_vecs_list, axis=0)
    sample_docs = np.concatenate(sample_docs_list, axis=0)
    calibration = _compute_calibration(sample_vecs, sample_docs, seed=seed)

    # Include active document vectors in clustering fit (up to 24K) so every document shapes the topic space.
    fit_vecs = sample_vecs
    if 0 < n_active_docs <= 24_000:
        act_doc_vecs = doc_vecs_f32[doc_active & has_vecs]
        if len(act_doc_vecs):
            fit_vecs = np.concatenate([sample_vecs, act_doc_vecs], axis=0)

    init_centers, _ = spherical_kmeans(fit_vecs, k_f, n_iter=15, seed=seed)
    k_f = len(init_centers)
    k_c = max(1, min(k_c, k_f))

    # Pass 2: exact assignment + exact streaming sum/descriptor accumulation over ALL active units.
    unit_fine_id = np.full(n_units, -1, dtype=np.int16)
    fine_sum = np.zeros((k_f, dim), dtype=np.float64)
    fine_counts = np.zeros(k_f, dtype=np.int64)
    fine_cos_sum = np.zeros(k_f, dtype=np.float64)
    fine_cos_sq = np.zeros(k_f, dtype=np.float64)
    fine_min_cos = np.full(k_f, np.inf, dtype=np.float64)
    fine_medoids = np.full(k_f, -1, dtype=np.int32)
    fine_best_cos = np.full(k_f, -2.0, dtype=np.float64)
    # Track top distinct-doc exemplars per region: dict[r] -> dict[doc_idx] -> (score, unit_idx)
    region_doc_best: list[dict[int, tuple[float, int]]] = [{} for _ in range(k_f)]

    centers_T = init_centers.T
    for g_start, g_end, block in bank.iter_chunks(CHUNK_SIZE):
        check_ram_guard()
        d_ids = unit_doc_idx[g_start:g_end]
        act_mask = doc_active[d_ids]
        if not act_mask.any():
            continue
        act_idx = np.flatnonzero(act_mask)
        sub = block[act_idx]
        sims = sub @ centers_T
        assigned = sims.argmax(axis=1).astype(np.int32)
        best_sim = sims[np.arange(len(assigned)), assigned]
        global_ids = g_start + act_idx
        unit_fine_id[global_ids] = assigned.astype(np.int16)

        _scatter_add_rows(fine_sum, assigned, sub)
        fine_counts += np.bincount(assigned, minlength=k_f)
        fine_cos_sum += np.bincount(assigned, weights=best_sim.astype(np.float64), minlength=k_f)
        fine_cos_sq += np.bincount(assigned, weights=best_sim.astype(np.float64) ** 2, minlength=k_f)
        np.minimum.at(fine_min_cos, assigned, best_sim)

        # Update medoid & top-doc exemplar candidates efficiently per present region.
        sub_docs = d_ids[act_idx]
        for r in np.unique(assigned):
            r_int = int(r)
            rmask = assigned == r
            r_scores = best_sim[rmask]
            r_units = global_ids[rmask]
            r_docs = sub_docs[rmask]
            top_local = int(np.argmax(r_scores))
            top_sc = float(r_scores[top_local])
            if top_sc > fine_best_cos[r_int]:
                fine_best_cos[r_int] = top_sc
                fine_medoids[r_int] = int(r_units[top_local])
            # Keep top 24 candidates from this chunk to keep dict bounded in O(1) memory.
            take_n = min(len(r_scores), 24)
            if len(r_scores) > take_n:
                top_idx = np.argpartition(-r_scores, take_n - 1)[:take_n]
            else:
                top_idx = np.arange(len(r_scores))
            bucket = region_doc_best[r_int]
            for ti in top_idx:
                sc = float(r_scores[ti])
                did = int(r_docs[ti])
                uid = int(r_units[ti])
                prev = bucket.get(did)
                if prev is None or sc > prev[0]:
                    bucket[did] = (sc, uid)
            if len(bucket) > 32:
                kept = sorted(bucket.items(), key=lambda kv: (-kv[1][0], kv[1][1]))[:24]
                region_doc_best[r_int] = dict(kept)

    # Finalize refined fine centroids & descriptors.
    fine_norms = np.linalg.norm(fine_sum, axis=1)
    fine_centroids = np.zeros((k_f, dim), dtype=np.float32)
    fine_cohesion = np.zeros(k_f, dtype=np.float32)
    fine_dispersion = np.ones(k_f, dtype=np.float32)
    fine_std_cos = np.zeros(k_f, dtype=np.float32)
    non_empty = (fine_counts > 0) & (fine_norms > 1e-12)
    fine_centroids[non_empty] = (fine_sum[non_empty] / fine_norms[non_empty, None]).astype(np.float32)
    fine_cohesion[non_empty] = np.clip(fine_norms[non_empty] / fine_counts[non_empty], 0.0, 1.0).astype(np.float32)
    fine_dispersion[non_empty] = np.sqrt(np.maximum(0.0, 1.0 - fine_cohesion[non_empty] ** 2)).astype(np.float32)
    for r in range(k_f):
        if fine_counts[r] > 0:
            mean_c = fine_cos_sum[r] / fine_counts[r]
            var_c = max(0.0, fine_cos_sq[r] / fine_counts[r] - mean_c * mean_c)
            fine_std_cos[r] = float(math.sqrt(var_c))
        else:
            fine_min_cos[r] = 0.0

    # Diverse exemplar units per region (distinct docs, highest cosine to region centroid).
    fine_exemplars = np.full((k_f, MAX_EXEMPLARS_PER_REGION), -1, dtype=np.int32)
    for r in range(k_f):
        if fine_counts[r] == 0:
            continue
        ordered = sorted(region_doc_best[r].values(), key=lambda pair: (-pair[0], pair[1]))
        chosen = [int(uid) for _, uid in ordered[:MAX_EXEMPLARS_PER_REGION]]
        if fine_medoids[r] >= 0 and int(fine_medoids[r]) not in chosen:
            chosen = [int(fine_medoids[r]), *chosen[: MAX_EXEMPLARS_PER_REGION - 1]]
        for j, uid in enumerate(chosen):
            fine_exemplars[r, j] = uid

    # Primary fine region per active document (nearest fine centroid to doc_vecs[d]).
    doc_primary_region = np.full(n_docs, -1, dtype=np.int32)
    if non_empty.any():
        act_docs_idx = np.flatnonzero(doc_active & has_vecs)
        if act_docs_idx.size:
            valid_r = np.flatnonzero(non_empty)
            valid_c = fine_centroids[valid_r]
            for s in range(0, act_docs_idx.size, 8192):
                sl = act_docs_idx[s : s + 8192]
                best = (doc_vecs_f32[sl] @ valid_c.T).argmax(axis=1)
                doc_primary_region[sl] = valid_r[best]

    # Corpus global centroid & novelty.
    corpus_sum = fine_sum.sum(axis=0)
    corpus_norm = float(np.linalg.norm(corpus_sum))
    corpus_centroid = (corpus_sum / max(corpus_norm, 1e-12)).astype(np.float32)
    corpus_cohesion = min(1.0, corpus_norm / max(1, int(fine_counts.sum())))
    corpus_dispersion = float(math.sqrt(max(0.0, 1.0 - corpus_cohesion * corpus_cohesion)))
    fine_novelty = np.zeros(k_f, dtype=np.float32)
    fine_novelty[non_empty] = (1.0 - (fine_centroids[non_empty] @ corpus_centroid)).astype(np.float32)

    # Level-1 Coarse Super-Regions over non-empty fine centroids (weighted by sqrt(unit_count)).
    fine_to_coarse = np.zeros(k_f, dtype=np.int32)
    valid_r = np.flatnonzero(non_empty)
    if len(valid_r) <= 1 or k_c <= 1:
        k_c = 1
        fine_to_coarse[:] = 0
    else:
        k_c = min(k_c, len(valid_r))
        w_fine = np.sqrt(fine_counts[valid_r].astype(np.float64))
        _, c_labels = spherical_kmeans(fine_centroids[valid_r], k_c, weights=w_fine, n_iter=15, seed=seed + 31)
        fine_to_coarse[valid_r] = c_labels
        if (~non_empty).any():
            fine_to_coarse[~non_empty] = 0

    coarse_sum = np.zeros((k_c, dim), dtype=np.float64)
    coarse_counts = np.zeros(k_c, dtype=np.int64)
    for r in range(k_f):
        if fine_counts[r] > 0:
            cid = int(fine_to_coarse[r])
            coarse_sum[cid] += fine_sum[r]
            coarse_counts[cid] += fine_counts[r]
    coarse_norms = np.linalg.norm(coarse_sum, axis=1)
    coarse_centroids = np.zeros((k_c, dim), dtype=np.float32)
    coarse_cohesion = np.zeros(k_c, dtype=np.float32)
    coarse_dispersion = np.ones(k_c, dtype=np.float32)
    c_non_empty = (coarse_counts > 0) & (coarse_norms > 1e-12)
    coarse_centroids[c_non_empty] = (coarse_sum[c_non_empty] / coarse_norms[c_non_empty, None]).astype(np.float32)
    coarse_cohesion[c_non_empty] = np.clip(
        coarse_norms[c_non_empty] / coarse_counts[c_non_empty], 0.0, 1.0
    ).astype(np.float32)
    coarse_dispersion[c_non_empty] = np.sqrt(
        np.maximum(0.0, 1.0 - coarse_cohesion[c_non_empty] ** 2)
    ).astype(np.float32)

    fine_siblings, fine_sibling_cos = _compute_sibling_table(fine_centroids, fine_counts, top_m=3)
    region_unit_offsets, region_unit_ids = _build_region_csr(unit_fine_id, k_f)

    return LatentHierarchy(
        dim=dim,
        k_fine=k_f,
        k_coarse=k_c,
        fine_centroids=fine_centroids,
        fine_sum=fine_sum,
        fine_counts=fine_counts,
        fine_cohesion=fine_cohesion,
        fine_dispersion=fine_dispersion,
        fine_std_cos=fine_std_cos,
        fine_min_cos=fine_min_cos.astype(np.float32),
        fine_medoids=fine_medoids,
        fine_exemplars=fine_exemplars,
        fine_novelty=fine_novelty,
        fine_siblings=fine_siblings,
        fine_sibling_cos=fine_sibling_cos,
        fine_to_coarse=fine_to_coarse,
        coarse_centroids=coarse_centroids,
        coarse_sum=coarse_sum,
        coarse_counts=coarse_counts,
        coarse_cohesion=coarse_cohesion,
        coarse_dispersion=coarse_dispersion,
        corpus_centroid=corpus_centroid,
        corpus_dispersion=corpus_dispersion,
        calibration=calibration,
        doc_vecs=doc_vecs_f32.astype(np.float16),
        doc_cohesion=doc_cohesion,
        doc_active=doc_active,
        doc_excluded=doc_excluded,
        doc_primary_region=doc_primary_region,
        unit_fine_id=unit_fine_id,
        region_unit_offsets=region_unit_offsets,
        region_unit_ids=region_unit_ids,
    )


def incremental_update_hierarchy(
    prev: LatentHierarchy,
    bank: SegmentedVectorBank,
    unit_doc_idx: np.ndarray,
    doc_unit_starts: np.ndarray,
    doc_unit_ends: np.ndarray,
    removed_doc_indices: Sequence[int],
    added_doc_indices: Sequence[int],
    *,
    recluster_fraction: float = 0.25,
) -> LatentHierarchy:
    """Apply an exact latent update (vector add/subtract + centroid/descriptor refresh).

    Falls back to a clean full hierarchy rebuild only if the corpus size changes by more
    than `recluster_fraction` or if all previously non-empty regions become empty.
    """
    n_docs_new = len(doc_unit_starts)
    n_units_new = len(bank)
    dim = prev.dim

    doc_active = np.zeros(n_docs_new, dtype=bool)
    doc_excluded = np.zeros(n_docs_new, dtype=bool)
    doc_active[: len(prev.doc_active)] = prev.doc_active
    doc_excluded[: len(prev.doc_excluded)] = prev.doc_excluded
    for d in removed_doc_indices:
        doc_active[int(d)] = False
    for d in added_doc_indices:
        doc_active[int(d)] = True
        doc_excluded[int(d)] = False

    prev_active_units = int(prev.fine_counts.sum())
    added_unit_count = sum(int(doc_unit_ends[d] - doc_unit_starts[d]) for d in added_doc_indices)
    removed_unit_count = sum(int(doc_unit_ends[d] - doc_unit_starts[d]) for d in removed_doc_indices)
    delta_total = added_unit_count + removed_unit_count
    if prev_active_units == 0 or (delta_total > recluster_fraction * max(prev_active_units, 1)):
        return build_hierarchy(
            bank=bank,
            unit_doc_idx=unit_doc_idx,
            doc_unit_starts=doc_unit_starts,
            doc_unit_ends=doc_unit_ends,
            doc_active=doc_active,
            doc_excluded=doc_excluded,
            k_fine=prev.k_fine,
            k_coarse=prev.k_coarse,
        )

    # Copy mutable arrays so `prev` remains untouched.
    k_f = prev.k_fine
    k_c = prev.k_coarse
    fine_sum = prev.fine_sum.copy()
    fine_counts = prev.fine_counts.copy()
    fine_centroids = prev.fine_centroids.copy()
    fine_cohesion = prev.fine_cohesion.copy()
    fine_dispersion = prev.fine_dispersion.copy()
    fine_std_cos = prev.fine_std_cos.copy()
    fine_min_cos = prev.fine_min_cos.copy()
    fine_medoids = prev.fine_medoids.copy()
    fine_exemplars = prev.fine_exemplars.copy()
    fine_to_coarse = prev.fine_to_coarse.copy()

    doc_vecs = np.zeros((n_docs_new, dim), dtype=np.float16)
    doc_vecs[: len(prev.doc_vecs)] = prev.doc_vecs
    doc_cohesion = np.zeros(n_docs_new, dtype=np.float32)
    doc_cohesion[: len(prev.doc_cohesion)] = prev.doc_cohesion
    doc_primary_region = np.full(n_docs_new, -1, dtype=np.int32)
    doc_primary_region[: len(prev.doc_primary_region)] = prev.doc_primary_region

    unit_fine_id = np.full(n_units_new, -1, dtype=np.int16)
    unit_fine_id[: len(prev.unit_fine_id)] = prev.unit_fine_id

    affected_regions: set[int] = set()

    # 1. Subtract removed documents' units from their fine regions.
    for d in removed_doc_indices:
        d_int = int(d)
        doc_primary_region[d_int] = -1
        lo, hi = int(doc_unit_starts[d_int]), int(doc_unit_ends[d_int])
        if lo >= hi:
            continue
        u_ids = np.arange(lo, hi, dtype=np.int64)
        old_r = unit_fine_id[lo:hi].astype(np.int32)
        valid = old_r >= 0
        if not valid.any():
            continue
        vecs = bank.take_rows(u_ids[valid])
        for r_val in np.unique(old_r[valid]):
            r_int = int(r_val)
            rmask = old_r[valid] == r_val
            fine_sum[r_int] -= vecs[rmask].sum(axis=0, dtype=np.float64)
            fine_counts[r_int] = max(0, int(fine_counts[r_int]) - int(rmask.sum()))
            affected_regions.add(r_int)
        unit_fine_id[lo:hi] = -1

    # Refresh centroids of regions that lost units BEFORE routing newly added units!
    for r_int in sorted(affected_regions):
        cnt = int(fine_counts[r_int])
        if cnt <= 0:
            fine_sum[r_int] = 0.0
            fine_centroids[r_int] = 0.0
        else:
            norm = float(np.linalg.norm(fine_sum[r_int]))
            fine_centroids[r_int] = (fine_sum[r_int] / max(norm, 1e-12)).astype(np.float32)

    # 2. Assign newly added documents' units to refreshed active fine centroids and add to sums.
    non_empty_r = np.flatnonzero(fine_counts > 0)
    if non_empty_r.size == 0:
        return build_hierarchy(
            bank=bank,
            unit_doc_idx=unit_doc_idx,
            doc_unit_starts=doc_unit_starts,
            doc_unit_ends=doc_unit_ends,
            doc_active=doc_active,
            doc_excluded=doc_excluded,
            k_fine=prev.k_fine,
            k_coarse=prev.k_coarse,
        )

    valid_centers_T = fine_centroids[non_empty_r].T
    for d in added_doc_indices:
        d_int = int(d)
        lo, hi = int(doc_unit_starts[d_int]), int(doc_unit_ends[d_int])
        if lo >= hi:
            continue
        u_ids = np.arange(lo, hi, dtype=np.int64)
        vecs = bank.take_rows(u_ids)
        d_sum = vecs.sum(axis=0, dtype=np.float64)
        d_norm = float(np.linalg.norm(d_sum))
        if d_norm > 1e-12:
            d_vec = (d_sum / d_norm).astype(np.float32)
            doc_vecs[d_int] = d_vec.astype(np.float16)
            doc_cohesion[d_int] = float(d_norm / len(vecs))
            doc_primary_region[d_int] = int(non_empty_r[int((d_vec @ valid_centers_T).argmax())])
        local_best = (vecs @ valid_centers_T).argmax(axis=1)
        assigned = non_empty_r[local_best].astype(np.int32)
        unit_fine_id[lo:hi] = assigned.astype(np.int16)
        for r_val in np.unique(assigned):
            r_int = int(r_val)
            rmask = assigned == r_val
            fine_sum[r_int] += vecs[rmask].sum(axis=0, dtype=np.float64)
            fine_counts[r_int] += int(rmask.sum())
            affected_regions.add(r_int)

    # 3. Rebuild CSR & refresh centroids/descriptors for affected fine regions.
    region_unit_offsets, region_unit_ids = _build_region_csr(unit_fine_id, k_f)
    for r_int in sorted(affected_regions):
        cnt = int(fine_counts[r_int])
        if cnt <= 0:
            fine_sum[r_int] = 0.0
            fine_centroids[r_int] = 0.0
            fine_cohesion[r_int] = 0.0
            fine_dispersion[r_int] = 1.0
            fine_std_cos[r_int] = 0.0
            fine_min_cos[r_int] = 0.0
            fine_medoids[r_int] = -1
            fine_exemplars[r_int, :] = -1
            continue
        norm = float(np.linalg.norm(fine_sum[r_int]))
        c_vec = (fine_sum[r_int] / max(norm, 1e-12)).astype(np.float32)
        fine_centroids[r_int] = c_vec
        coh = min(1.0, norm / cnt)
        fine_cohesion[r_int] = float(coh)
        fine_dispersion[r_int] = float(math.sqrt(max(0.0, 1.0 - coh * coh)))
        lo = int(region_unit_offsets[r_int])
        hi = int(region_unit_offsets[r_int + 1])
        r_units = region_unit_ids[lo:hi]
        r_sims = bank.dot_rows(r_units, c_vec)
        fine_std_cos[r_int] = float(np.std(r_sims)) if r_sims.size else 0.0
        fine_min_cos[r_int] = float(np.min(r_sims)) if r_sims.size else 0.0
        order = np.argsort(-r_sims, kind="stable")
        fine_medoids[r_int] = int(r_units[order[0]])
        seen_docs: set[int] = set()
        ex: list[int] = []
        for idx_pos in order:
            uid = int(r_units[idx_pos])
            did = int(unit_doc_idx[uid])
            if did not in seen_docs:
                seen_docs.add(did)
                ex.append(uid)
                if len(ex) >= MAX_EXEMPLARS_PER_REGION:
                    break
        fine_exemplars[r_int, :] = -1
        for j, uid in enumerate(ex):
            fine_exemplars[r_int, j] = uid

    # 4. Recompute primary fine region for ALL active docs against updated centroids (fast <5ms for 17K docs).
    doc_primary_region[:] = -1
    nz_fine = np.flatnonzero(fine_counts > 0)
    if nz_fine.size:
        doc_vecs_f32 = doc_vecs.astype(np.float32)
        doc_norms_check = np.linalg.norm(doc_vecs_f32, axis=1)
        act_valid_docs = np.flatnonzero(doc_active & (doc_norms_check > 1e-12))
        if act_valid_docs.size:
            valid_c_T = fine_centroids[nz_fine].T
            for s in range(0, act_valid_docs.size, 8192):
                sl = act_valid_docs[s : s + 8192]
                doc_primary_region[sl] = nz_fine[(doc_vecs_f32[sl] @ valid_c_T).argmax(axis=1)]

    # 5. Recompute coarse level, corpus centroid, novelty, and sibling links.
    coarse_sum = np.zeros((k_c, dim), dtype=np.float64)
    coarse_counts = np.zeros(k_c, dtype=np.int64)
    for r in range(k_f):
        if fine_counts[r] > 0:
            cid = int(fine_to_coarse[r])
            coarse_sum[cid] += fine_sum[r]
            coarse_counts[cid] += fine_counts[r]
    coarse_norms = np.linalg.norm(coarse_sum, axis=1)
    coarse_centroids = np.zeros((k_c, dim), dtype=np.float32)
    coarse_cohesion = np.zeros(k_c, dtype=np.float32)
    coarse_dispersion = np.ones(k_c, dtype=np.float32)
    c_non_empty = (coarse_counts > 0) & (coarse_norms > 1e-12)
    coarse_centroids[c_non_empty] = (coarse_sum[c_non_empty] / coarse_norms[c_non_empty, None]).astype(np.float32)
    coarse_cohesion[c_non_empty] = np.clip(
        coarse_norms[c_non_empty] / coarse_counts[c_non_empty], 0.0, 1.0
    ).astype(np.float32)
    coarse_dispersion[c_non_empty] = np.sqrt(
        np.maximum(0.0, 1.0 - coarse_cohesion[c_non_empty] ** 2)
    ).astype(np.float32)

    corpus_sum = fine_sum.sum(axis=0)
    corpus_norm = float(np.linalg.norm(corpus_sum))
    corpus_centroid = (corpus_sum / max(corpus_norm, 1e-12)).astype(np.float32)
    corpus_cohesion = min(1.0, corpus_norm / max(1, int(fine_counts.sum())))
    corpus_dispersion = float(math.sqrt(max(0.0, 1.0 - corpus_cohesion * corpus_cohesion)))
    fine_novelty = np.zeros(k_f, dtype=np.float32)
    nz = fine_counts > 0
    fine_novelty[nz] = (1.0 - (fine_centroids[nz] @ corpus_centroid)).astype(np.float32)
    fine_siblings, fine_sibling_cos = _compute_sibling_table(fine_centroids, fine_counts, top_m=3)

    return LatentHierarchy(
        dim=dim,
        k_fine=k_f,
        k_coarse=k_c,
        fine_centroids=fine_centroids,
        fine_sum=fine_sum,
        fine_counts=fine_counts,
        fine_cohesion=fine_cohesion,
        fine_dispersion=fine_dispersion,
        fine_std_cos=fine_std_cos,
        fine_min_cos=fine_min_cos,
        fine_medoids=fine_medoids,
        fine_exemplars=fine_exemplars,
        fine_novelty=fine_novelty,
        fine_siblings=fine_siblings,
        fine_sibling_cos=fine_sibling_cos,
        fine_to_coarse=fine_to_coarse,
        coarse_centroids=coarse_centroids,
        coarse_sum=coarse_sum,
        coarse_counts=coarse_counts,
        coarse_cohesion=coarse_cohesion,
        coarse_dispersion=coarse_dispersion,
        corpus_centroid=corpus_centroid,
        corpus_dispersion=corpus_dispersion,
        calibration=dict(prev.calibration),
        doc_vecs=doc_vecs,
        doc_cohesion=doc_cohesion,
        doc_active=doc_active,
        doc_excluded=doc_excluded,
        doc_primary_region=doc_primary_region,
        unit_fine_id=unit_fine_id,
        region_unit_offsets=region_unit_offsets,
        region_unit_ids=region_unit_ids,
    )
