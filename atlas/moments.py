"""Positive-feature additive moments for an epoch-pinned Atlas.

This is the first Milestone 1 numeric primitive. It deliberately contains no
encoder, ANN index, graph, persistence layer, or serving claims. Callers supply
canonical epoch-fixed unit vectors and block paths.

The initial frozen map is a positive RBF anchor map. Milestone 2 may replace
the maps with trained ``phi_Q``/``phi_K`` functions, but must preserve their
strict positivity and version them with the representation epoch.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
from typing import Hashable, Sequence

import numpy as np


FloatArray = np.ndarray


def _map_one(feature_map: FixedPositiveRbfMap, vector: FloatArray, name: str) -> FloatArray:
    values = np.asarray(vector, dtype=np.float64)
    if values.shape != (feature_map.input_dim,):
        raise ValueError(
            f"{name} must have shape ({feature_map.input_dim},), got {values.shape}"
        )
    return feature_map(values)


@dataclass(frozen=True)
class FixedPositiveRbfMap:
    """Deterministic strictly-positive RBF features over a fixed anchor bank.

    ``anchors`` are selected from a query-blind corpus sample and frozen for
    one representation epoch. ``floor`` prevents floating-point underflow from
    producing exact zeros, preserving the positive-kernel invariant.
    """

    anchors: FloatArray
    bandwidth: float
    floor: float = 1e-12

    def __post_init__(self) -> None:
        anchors = np.array(self.anchors, dtype=np.float64, copy=True)
        if anchors.ndim != 2 or anchors.shape[0] == 0 or anchors.shape[1] == 0:
            raise ValueError("anchors must have shape (features, input_dim)")
        if not np.isfinite(anchors).all():
            raise ValueError("anchors must be finite")
        if not np.isfinite(self.bandwidth) or self.bandwidth <= 0:
            raise ValueError("bandwidth must be finite and positive")
        if not np.isfinite(self.floor) or not (0 < self.floor < 1):
            raise ValueError("floor must be finite and between 0 and 1")
        anchors.setflags(write=False)
        object.__setattr__(self, "anchors", anchors)

    @property
    def input_dim(self) -> int:
        return int(self.anchors.shape[1])

    @property
    def output_dim(self) -> int:
        return int(self.anchors.shape[0])

    @classmethod
    def fit(
        cls,
        vectors: FloatArray,
        *,
        unit_ids: Sequence[str] | None = None,
        n_features: int = 64,
        seed: int = 0,
        floor: float = 1e-12,
    ) -> "FixedPositiveRbfMap":
        """Choose a stable, query-blind anchor sample and median RBF width.

        Selection is by a seeded SHA-256 ordering of stable unit IDs, so the
        same epoch corpus yields the same anchor bank independent of iteration
        order. If IDs are omitted, row indices are used and callers must retain
        the original row order.
        """

        if isinstance(vectors, np.ndarray) and np.issubdtype(vectors.dtype, np.floating):
            arr = vectors
        else:
            arr = np.asarray(vectors, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[0] == 0 or arr.shape[1] == 0:
            raise ValueError("vectors must have shape (n_units, input_dim)")
        for start in range(0, arr.shape[0], 4096):
            chunk = np.asarray(arr[start : start + 4096], dtype=np.float64)
            if not np.isfinite(chunk).all():
                raise ValueError("vectors must be finite")
        if n_features <= 0:
            raise ValueError("n_features must be positive")
        if unit_ids is None:
            ids = [str(index) for index in range(arr.shape[0])]
        else:
            ids = [str(unit_id) for unit_id in unit_ids]
            if len(ids) != arr.shape[0]:
                raise ValueError("unit_ids length must match vectors")
            if len(set(ids)) != len(ids):
                raise ValueError("unit_ids must be unique")

        ranked = sorted(
            range(arr.shape[0]),
            key=lambda index: hashlib.sha256(
                f"{seed}\0{ids[index]}".encode("utf-8")
            ).digest(),
        )
        selected = ranked[: min(n_features, arr.shape[0])]
        anchors = np.asarray(arr[selected], dtype=np.float64)

        if anchors.shape[0] == 1:
            bandwidth = 1.0
        else:
            delta = anchors[:, None, :] - anchors[None, :, :]
            distances = np.sqrt(np.sum(delta * delta, axis=-1))
            upper = distances[np.triu_indices(anchors.shape[0], k=1)]
            nonzero = upper[upper > 0]
            bandwidth = float(np.median(nonzero)) if nonzero.size else 1.0

        return cls(anchors=anchors, bandwidth=bandwidth, floor=floor)

    def __call__(self, vectors: FloatArray) -> FloatArray:
        values = np.asarray(vectors, dtype=np.float64)
        if values.ndim == 0 or values.shape[-1] != self.input_dim:
            raise ValueError(
                f"last input dimension must be {self.input_dim}, got {values.shape}"
            )
        if not np.isfinite(values).all():
            raise ValueError("input vectors must be finite")
        delta = values[..., None, :] - self.anchors
        squared_distance = np.sum(delta * delta, axis=-1)
        exponent = -squared_distance / (2.0 * self.bandwidth * self.bandwidth)
        return np.exp(np.maximum(exponent, np.log(self.floor)))


@dataclass
class _BlockMoment:
    total: FloatArray
    mass: FloatArray
    count: int = 0


@dataclass(frozen=True)
class MomentSummary:
    """One query-conditioned block summary, or an explicit abstention."""

    value: FloatArray | None
    mass: float
    count: int
    abstain: bool


class MomentForest:
    """Incremental additive moments over caller-supplied hierarchical paths.

    Each active unit contributes ``outer(phi_K(key), value)`` and ``phi_K(key)``
    to every block in its root-to-leaf path. The class retains only unit-to-
    block membership metadata; the caller's epoch-pinned unit store remains the
    source of truth for vectors needed to remove a contribution.

    Accumulators use float64 so update/rebuild parity can be checked before a
    later storage layer serializes the published moments as float32.
    """

    def __init__(
        self,
        key_map: FixedPositiveRbfMap,
        *,
        value_dim: int,
        query_map: FixedPositiveRbfMap | None = None,
        mass_epsilon: float = 1e-12,
    ) -> None:
        if value_dim <= 0:
            raise ValueError("value_dim must be positive")
        if not np.isfinite(mass_epsilon) or mass_epsilon < 0:
            raise ValueError("mass_epsilon must be finite and nonnegative")
        self.key_map = key_map
        self.query_map = query_map or key_map
        if self.key_map.output_dim != self.query_map.output_dim:
            raise ValueError("key_map and query_map output dimensions must match")
        self.value_dim = int(value_dim)
        self.mass_epsilon = float(mass_epsilon)
        self._blocks: dict[Hashable, _BlockMoment] = {}
        self._unit_paths: dict[str, tuple[Hashable, ...]] = {}
        self._unit_contributions: dict[str, bytes] = {}
        self._shared_blocks: set[Hashable] = set()
        self._unit_paths_shared = False
        self._unit_contributions_shared = False

    def fork(self) -> "MomentForest":
        """Return a cheap mutable fork; copy block accumulators only when written.

        The epoch feature maps are immutable. The fork gets its own block table,
        while untouched block arrays and membership maps are shared until the
        first update. This lets a snapshot candidate stage a small maintenance
        delta without copying every corpus moment.
        """
        fork = object.__new__(MomentForest)
        fork.key_map = self.key_map
        fork.query_map = self.query_map
        fork.value_dim = self.value_dim
        fork.mass_epsilon = self.mass_epsilon
        fork._blocks = dict(self._blocks)
        fork._unit_paths = self._unit_paths
        fork._unit_contributions = self._unit_contributions

        shared = set(self._blocks)
        self._shared_blocks.update(shared)
        self._unit_paths_shared = True
        self._unit_contributions_shared = True
        fork._shared_blocks = shared
        fork._unit_paths_shared = True
        fork._unit_contributions_shared = True
        return fork

    def _own_block(self, block_id: Hashable) -> None:
        if block_id not in self._shared_blocks:
            return
        moment = self._blocks.get(block_id)
        if moment is not None:
            self._blocks[block_id] = _BlockMoment(
                total=moment.total.copy(),
                mass=moment.mass.copy(),
                count=moment.count,
            )
        self._shared_blocks.discard(block_id)

    def _own_unit_maps(self) -> None:
        if self._unit_paths_shared:
            self._unit_paths = dict(self._unit_paths)
            self._unit_paths_shared = False
        if self._unit_contributions_shared:
            self._unit_contributions = dict(self._unit_contributions)
            self._unit_contributions_shared = False

    @property
    def active_count(self) -> int:
        return len(self._unit_paths)

    @property
    def block_ids(self) -> tuple[Hashable, ...]:
        return tuple(self._blocks)

    def add(
        self,
        unit_id: str,
        block_path: Sequence[Hashable],
        key_vector: FloatArray,
        value_vector: FloatArray,
    ) -> None:
        """Add one epoch-fixed unit to every block in ``block_path``."""

        unit_id = str(unit_id)
        if not unit_id:
            raise ValueError("unit_id must be non-empty")
        if unit_id in self._unit_paths:
            raise ValueError(f"unit already active: {unit_id}")
        path = tuple(block_path)
        if not path or len(set(path)) != len(path):
            raise ValueError("block_path must be non-empty and contain no repeats")

        key_features = _map_one(self.key_map, key_vector, "key_vector")
        value = self._validate_value(value_vector)
        contribution = np.outer(key_features, value)

        # Detach metadata before any accumulator write so allocation failures
        # cannot leave shared parent/child membership out of sync.
        self._own_unit_maps()

        for block_id in path:
            moment = self._blocks.get(block_id)
            if moment is None:
                moment = _BlockMoment(
                    total=np.zeros((self.key_map.output_dim, self.value_dim), dtype=np.float64),
                    mass=np.zeros(self.key_map.output_dim, dtype=np.float64),
                )
                self._blocks[block_id] = moment
            else:
                self._own_block(block_id)
                moment = self._blocks[block_id]
            moment.total += contribution
            moment.mass += key_features
            moment.count += 1
        self._unit_paths[unit_id] = path
        self._unit_contributions[unit_id] = self._digest_contribution(
            key_features, value
        )

    def remove(
        self,
        unit_id: str,
        key_vector: FloatArray,
        value_vector: FloatArray,
    ) -> None:
        """Subtract a retired unit using its original epoch-pinned vectors.

        The source/unit store must supply the exact vectors used by ``add``.
        Source-versioned IDs and hashes belong in the enclosing manifest.
        """

        unit_id = str(unit_id)
        if unit_id not in self._unit_paths:
            raise KeyError(f"unit is not active: {unit_id}")
        key_features = _map_one(self.key_map, key_vector, "key_vector")
        value = self._validate_value(value_vector)
        contribution = np.outer(key_features, value)
        path = self._unit_paths[unit_id]
        if self._digest_contribution(key_features, value) != self._unit_contributions[unit_id]:
            raise ValueError(f"removal vectors do not match the added contribution for {unit_id}")

        for block_id in path:
            moment = self._blocks.get(block_id)
            if moment is None or moment.count <= 0:
                raise RuntimeError(f"corrupt block membership for {unit_id}")

        # Detach all touched state before subtracting any contribution.
        self._own_unit_maps()
        for block_id in path:
            self._own_block(block_id)

        for block_id in path:
            moment = self._blocks[block_id]
            moment.total -= contribution
            moment.mass -= key_features
            moment.count -= 1
            if moment.count == 0:
                # Retire empty leaves and ancestors instead of retaining
                # tombstone accumulators in the published block set.
                del self._blocks[block_id]
        del self._unit_paths[unit_id]
        del self._unit_contributions[unit_id]

    def summary(self, block_id: Hashable, query_vector: FloatArray) -> MomentSummary:
        """Return ``phi_Q(q)^T T / phi_Q(q)^T u`` for a block.

        A low-mass/empty block abstains instead of clamping its denominator.
        """
        query_features = _map_one(self.query_map, query_vector, "query_vector")
        return self.summary_from_features(block_id, query_features)

    def summary_from_features(
        self, block_id: Hashable, query_features: FloatArray
    ) -> MomentSummary:
        """Summarize using one precomputed positive query feature vector.

        This lets a router encode the query once and reuse its features across
        the nodes it inspects.
        """

        query_features = np.asarray(query_features, dtype=np.float64)
        if query_features.shape != (self.query_map.output_dim,):
            raise ValueError(
                "query_features must have shape "
                f"({self.query_map.output_dim},), got {query_features.shape}"
            )
        if not np.isfinite(query_features).all() or np.any(query_features <= 0.0):
            raise ValueError("query_features must be finite and strictly positive")
        moment = self._blocks.get(block_id)
        if moment is None:
            return MomentSummary(value=None, mass=0.0, count=0, abstain=True)
        mass = float(np.dot(query_features, moment.mass))
        if moment.count == 0 or mass < self.mass_epsilon:
            return MomentSummary(value=None, mass=mass, count=moment.count, abstain=True)
        value = np.asarray(query_features @ moment.total / mass, dtype=np.float64)
        return MomentSummary(value=value, mass=mass, count=moment.count, abstain=False)

    def block_state(self, block_id: Hashable) -> tuple[FloatArray, FloatArray, int] | None:
        """Return defensive copies of ``(T, u, count)`` for audits."""

        moment = self._blocks.get(block_id)
        if moment is None:
            return None
        return moment.total.copy(), moment.mass.copy(), moment.count

    def _validate_value(self, value_vector: FloatArray) -> FloatArray:
        value = np.asarray(value_vector, dtype=np.float64)
        if value.shape != (self.value_dim,):
            raise ValueError(
                f"value vector must have shape ({self.value_dim},), got {value.shape}"
            )
        if not np.isfinite(value).all():
            raise ValueError("value vector must be finite")
        return value

    @staticmethod
    def _digest_contribution(key_features: FloatArray, value: FloatArray) -> bytes:
        digest = hashlib.sha256()
        digest.update(np.asarray(key_features, dtype="<f8").tobytes())
        digest.update(np.asarray(value, dtype="<f8").tobytes())
        return digest.digest()


def mean_multivector_value(multivectors: FloatArray) -> FloatArray:
    """Milestone 1 value transform: mean-pool a unit's local multivectors."""

    vectors = np.asarray(multivectors, dtype=np.float64)
    if vectors.ndim != 2 or vectors.shape[0] == 0 or vectors.shape[1] == 0:
        raise ValueError("multivectors must have shape (m, d), with m,d > 0")
    if not np.isfinite(vectors).all():
        raise ValueError("multivectors must be finite")
    return np.mean(vectors, axis=0)
