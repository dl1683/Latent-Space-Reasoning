"""Public Latent Atlas engine — ONLY two jobs: orient() and maintain().

Zero raw file reads inside orient(). Zero cloud calls at serve time.
Calling agent harnesses open returned verified pointers directly with their own tools.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Mapping
from dataclasses import asdict, dataclass, replace
import math
from pathlib import Path
from threading import Lock
import time
from types import MappingProxyType
from typing import Any, Callable, Sequence

import numpy as np

from .transport import Transport, diffuse, select_candidates

from .chunk import iter_directory_sources, tokenize_generic
from .custody import Pin, Publication
from .embed import Encoder, HashingEncoder
from .snapshot import (
    AtlasSnapshot,
    EdgeScorerFn,
    MaintenanceReport,
    Pointer,
    dequantize_multivec,
)


@dataclass(frozen=True)
class FunnelTelemetry:
    n_active_units: int
    n_seeds: int
    frontier_size: int
    edges_examined: int
    dropped_mass_total: float
    selected_total: int
    selected_direct_seeds: int
    selected_diffused_bridges: int
    route_ms: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class OrientationResult:
    """Output of atlas.orient() — planner-facing orientation + dumb verified pointers."""

    query: str
    orientation_text: str
    pointers: tuple[Pointer, ...]
    pointer_roles: tuple[str, ...]  # "direct" | "bridge"
    pointer_scores: tuple[float, ...]
    sufficiency_score: float
    partial: bool
    epoch_id: int
    data_version: int
    funnel: FunnelTelemetry

    def to_dict(self) -> dict[str, Any]:
        return {
            "query": self.query,
            "orientation_text": self.orientation_text,
            "pointers": [p.to_dict() for p in self.pointers],
            "pointer_roles": list(self.pointer_roles),
            "pointer_scores": [round(float(s), 6) for s in self.pointer_scores],
            "sufficiency_score": round(float(self.sufficiency_score), 4),
            "partial": self.partial,
            "epoch_id": self.epoch_id,
            "data_version": self.data_version,
            "funnel": self.funnel.to_dict(),
        }


@dataclass(frozen=True, slots=True)
class _PinnedRows(Mapping[int, Mapping[int, float]]):
    """Read-only bounded graph rows detached from the mutable snapshot."""

    _active_ids: frozenset[int]
    _dst: np.ndarray
    _weights: np.ndarray
    _lengths: np.ndarray
    _delta: Mapping[int, Mapping[int, float]]

    def __getitem__(self, uid: int) -> Mapping[int, float]:
        uid = int(uid)
        if uid not in self._active_ids:
            raise KeyError(uid)
        row = self._delta.get(uid)
        if row is not None:
            return row
        n = int(self._lengths[uid])
        return MappingProxyType({
            int(dst): float(weight)
            for dst, weight in zip(self._dst[uid, :n], self._weights[uid, :n])
        })

    def __iter__(self):
        raise RuntimeError("full-graph iteration is forbidden on pinned lazy rows")

    def __len__(self) -> int:
        return len(self._active_ids)


@dataclass(frozen=True)
class _EnginePinState:
    """Immutable, version-bound inputs consumed by one orient callback."""

    epoch_id: int
    data_version: int
    active_ids: np.ndarray
    active_set: frozenset[int]
    id_to_pos: np.ndarray
    z_matrix: np.ndarray
    center: np.ndarray
    idf_epoch: Mapping[str, float]
    epoch_unit_count: int
    sparse_top_l: int
    posting_df_cap: int
    sparse_signatures: Mapping[int, Mapping[str, float]]
    postings: Mapping[str, tuple[tuple[int, float], ...]]
    rows: _PinnedRows
    max_degree: int
    mv_off: np.ndarray
    mv_q: np.ndarray
    mv_s: np.ndarray
    pointers: Mapping[int, Pointer]
    whiten_w0: np.ndarray | None = None

    @property
    def n_active(self) -> int:
        return len(self.active_ids)

    def center_vector(self, x: np.ndarray) -> np.ndarray:
        diff = np.asarray(x, dtype=np.float32) - self.center
        if self.whiten_w0 is not None:
            diff = diff @ self.whiten_w0.T
        norm = float(np.linalg.norm(diff))
        if norm < 1e-8:
            return np.asarray(x, dtype=np.float32).copy()
        return (diff / norm).astype(np.float32, copy=False)

    def compute_sparse_sig(self, tokens: Sequence[str]) -> dict[str, float]:
        if not tokens:
            return {}
        default_idf = math.log(max(self.epoch_unit_count, 2) + 1.0)
        scored = []
        for token in set(tokens):
            plist = self.postings.get(token)
            if not plist or len(plist) > self.posting_df_cap:
                continue
            idf = self.idf_epoch.get(token, default_idf)
            if idf > 0.0:
                scored.append((idf, token))
        scored.sort(key=lambda item: (-item[0], item[1]))
        top = scored[: self.sparse_top_l]
        norm = math.sqrt(sum(weight * weight for weight, _ in top))
        if norm <= 1e-12:
            return {}
        return {term: float(weight / norm) for weight, term in top}

    def multivec(self, uid: int) -> np.ndarray:
        start, end = int(self.mv_off[uid]), int(self.mv_off[uid + 1])
        return dequantize_multivec(self.mv_q[start:end], self.mv_s[start:end])

    def z_for(self, uid: int) -> np.ndarray:
        pos = int(self.id_to_pos[uid])
        if pos < 0:
            raise KeyError(uid)
        return self.z_matrix[pos]


def _readonly(array: np.ndarray) -> np.ndarray:
    array.setflags(write=False)
    return array


def _capture_engine_pin(snapshot: AtlasSnapshot) -> _EnginePinState:
    """Capture the exact latent providers used by orient as immutable state."""
    with snapshot._lock:
        active_view, z_view = snapshot._ensure_z_matrix()
        active_ids = _readonly(np.array(active_view, dtype=np.int32, copy=True))
        z_matrix = _readonly(np.array(z_view, copy=True))
        active_set = frozenset(int(uid) for uid in active_ids)
        id_to_pos = np.full(snapshot._n, -1, dtype=np.int32)
        if active_ids.size:
            id_to_pos[active_ids] = np.arange(active_ids.size, dtype=np.int32)
        id_to_pos = _readonly(id_to_pos)

        sparse_signatures = MappingProxyType({
            uid: MappingProxyType(dict(snapshot._sparse_sigs[uid]))
            for uid in active_set
        })
        postings = MappingProxyType({
            term: tuple(
                (int(uid), float(weight))
                for uid, weight in entries.items()
                if int(uid) in active_set
            )
            for term, entries in snapshot.postings.items()
        })
        delta = MappingProxyType({
            int(uid): MappingProxyType(dict(row))
            for uid, row in snapshot._delta_adj.items()
            if int(uid) in active_set
        })
        rows = _PinnedRows(
            active_set,
            _readonly(np.array(snapshot._adj_dst[: snapshot._n], copy=True)),
            _readonly(np.array(snapshot._adj_w[: snapshot._n], copy=True)),
            _readonly(np.array(snapshot._adj_len[: snapshot._n], copy=True)),
            delta,
        )

        mv_off = _readonly(np.array(snapshot._mv_off[: snapshot._n + 1], copy=True))
        used_mv = int(mv_off[-1]) if mv_off.size else 0
        mv_q = _readonly(np.array(snapshot._mvq[:used_mv], copy=True))
        mv_s = _readonly(np.array(snapshot._mvs[:used_mv], copy=True))
        pointers = MappingProxyType({uid: snapshot._pointer_at(uid) for uid in active_set})
        whiten_w0 = (
            _readonly(np.array(snapshot.whiten_w0, dtype=np.float32, copy=True))
            if snapshot.whiten_w0 is not None
            else None
        )

        return _EnginePinState(
            epoch_id=int(snapshot.epoch_id),
            data_version=int(snapshot.data_version),
            active_ids=active_ids,
            active_set=active_set,
            id_to_pos=id_to_pos,
            z_matrix=z_matrix,
            center=_readonly(np.array(snapshot.mu_epoch, dtype=np.float32, copy=True)),
            idf_epoch=MappingProxyType(dict(snapshot.idf_epoch)),
            epoch_unit_count=int(snapshot.epoch_unit_count),
            sparse_top_l=int(snapshot.sparse_top_l),
            posting_df_cap=int(snapshot.posting_df_cap),
            sparse_signatures=sparse_signatures,
            postings=postings,
            rows=rows,
            max_degree=int(snapshot.max_degree),
            mv_off=mv_off,
            mv_q=mv_q,
            mv_s=mv_s,
            pointers=pointers,
            whiten_w0=whiten_w0,
        )


class Atlas:
    """Free-flowing Latent Atlas: orient(query) + maintain() only."""

    def __init__(
        self,
        snapshot: AtlasSnapshot,
        encoder: Encoder,
        *,
        reader_fn: Callable[[str, OrientationResult], str] | None = None,
    ) -> None:
        self.snapshot = snapshot
        self.encoder = encoder
        # Optional co-evolved local latent reader hook (Milestone 2)
        self.reader_fn = reader_fn
        # Ephemeral session scratchpad keyed by session_id -> (epoch_id, data_version, seen_uids)
        self._sessions: dict[str, tuple[int, int, set[int]]] = {}
        self._session_lock = Lock()
        self._maintenance_lock = Lock()
        initial_state = _capture_engine_pin(snapshot)
        self._publication = Publication(Pin(initial_state.epoch_id, 0, initial_state))

    def head(self) -> Pin[_EnginePinState]:
        """Return the currently published immutable orientation pin."""
        return self._publication.head()

    @classmethod
    def build_directory(
        cls,
        root_dir: str | Path,
        encoder: Encoder | None = None,
        **snapshot_kwargs: Any,
    ) -> "Atlas":
        enc = encoder or HashingEncoder(dim=256)
        sources = iter_directory_sources(str(root_dir))
        snap = AtlasSnapshot.build_from_sources(sources, enc, **snapshot_kwargs)
        return cls(snap, enc)

    @classmethod
    def load(
        cls,
        atlas_dir: str | Path,
        encoder: Encoder,
        *,
        edge_scorer: EdgeScorerFn | None = None,
    ) -> "Atlas":
        snap = AtlasSnapshot.load(atlas_dir, edge_scorer=edge_scorer)
        return cls(snap, encoder)

    def save(self, atlas_dir: str | Path) -> Path:
        with self._maintenance_lock:
            return self.snapshot.save(atlas_dir)

    # ------------------------------------------------------------------
    # Job 1: maintain() — grow, update, enrich, withdraw, rotate
    # ------------------------------------------------------------------

    def maintain(
        self,
        *,
        add_or_edit_sources: Sequence[tuple[str, bytes]] = (),
        withdraw_sources: Sequence[str] = (),
        enrich: bool = False,
        rotate_epoch: bool = False,
        new_edge_scorer: EdgeScorerFn | None = None,
        max_subspans: int = 4,
    ) -> MaintenanceReport:
        """Continuously grow, edit, withdraw, enrich, or rotate the Atlas."""
        with self._maintenance_lock:
            expected = self._publication.head()
            with self.snapshot._lock:
                candidate = self.snapshot._fork_mutable()
                report = candidate._maintain_in_place(
                    add_or_edit_sources=add_or_edit_sources,
                    withdraw_sources=withdraw_sources,
                    encoder=self.encoder if add_or_edit_sources else None,
                    max_subspans=max_subspans,
                    enrich=enrich,
                    rotate_epoch=rotate_epoch,
                    new_edge_scorer=new_edge_scorer,
                )
                changed = (
                    report.epoch_id != expected.payload.epoch_id
                    or report.data_version != expected.payload.data_version
                )
                if changed:
                    # Pin capture can allocate and validate many providers. Keep
                    # the live snapshot untouched until that entire step succeeds.
                    replacement_state = _capture_engine_pin(candidate)
                    replacement = Pin(
                        replacement_state.epoch_id,
                        expected.version + 1,
                        replacement_state,
                    )
                    previous_state = self.snapshot.__dict__
                    self.snapshot._adopt_mutable(candidate)
                    try:
                        published = self._publication.publish(expected, replacement)
                    except BaseException:
                        self.snapshot.__dict__ = previous_state
                        raise
                    if not published:
                        self.snapshot.__dict__ = previous_state
                        raise RuntimeError(
                            "Atlas publication head changed during serialized maintenance"
                        )
            with self._session_lock:
                stale = [
                    sid
                    for sid, (ep, dv, _) in self._sessions.items()
                    if ep != report.epoch_id or dv != report.data_version
                ]
                for sid in stale:
                    self._sessions.pop(sid, None)
        return report

    # ------------------------------------------------------------------
    # Job 2: orient(query) — 100% local, latent-only orientation + pointers
    # ------------------------------------------------------------------

    def _orient_once(
        self,
        query: str,
        q_raw: np.ndarray,
        state: _EnginePinState,
        *,
        k: int,
        n_seeds: int,
        steps: int,
        alpha: float,
        frontier_cap: int,
        edge_budget: int | None,
        transport_quota: int,
        empty_seed_floor: float,
        drop_warn_threshold: float,
    ) -> OrientationResult:
        t0 = time.perf_counter()
        pinned_epoch = state.epoch_id
        pinned_ver = state.data_version
        active_ids_arr = state.active_ids
        Z = state.z_matrix
        active_set = state.active_set
        id_to_pos = state.id_to_pos

        n_act = state.n_active
        if n_act == 0:
            dt = (time.perf_counter() - t0) * 1000.0
            res = OrientationResult(
                query=query,
                orientation_text="Atlas is empty (0 active units). Ingest sources via maintain() first.",
                pointers=(),
                pointer_roles=(),
                pointer_scores=(),
                sufficiency_score=0.0,
                partial=False,
                epoch_id=pinned_epoch,
                data_version=pinned_ver,
                funnel=FunnelTelemetry(0, 0, 0, 0, 0.0, 0, 0, 0, dt),
            )
            return res

        # 1. Compute hybrid seed scores: epoch-centered dense + capped rare-IDF sparse
        q_cent = state.center_vector(q_raw)
        dense_scores = Z @ q_cent  # [n_act]

        # Sparse posting match (bounded, zero raw source reads)
        q_toks = tokenize_generic(query)
        q_sig = state.compute_sparse_sig(q_toks)
        lex_hits: dict[int, float] = defaultdict(float)
        for term, wq in q_sig.items():
            plist = state.postings.get(term)
            if not plist or len(plist) > state.posting_df_cap:
                continue
            for uid, posted_weight in plist:
                if uid in active_set:
                    wu = float(posted_weight)
                    if wu > 0.0:
                        lex_hits[uid] += wq * wu

        # Build hybrid seed pool: dense centered baseline + scale-calibrated sparse match.
        # Unit sparse signatures are L2-normalized over up to `sparse_top_l` terms, so a crisp
        # rare-term hit has raw dot product ~1/sqrt(L); scale by sqrt(L)/2 (capped at 1.0)
        # to restore [0, 1] scale parity with centered dense cosine across prose, code, and logs.
        top_d = min(max(n_seeds * 4, 32), n_act)
        if top_d < n_act:
            d_idx = np.argpartition(-dense_scores, top_d - 1)[:top_d]
        else:
            d_idx = np.arange(n_act)

        lex_scale = 0.5 * math.sqrt(max(int(state.sparse_top_l), 1))
        lex_cal: dict[int, float] = {
            uid: min(float(lsc) * lex_scale, 1.0) for uid, lsc in lex_hits.items()
        }
        seed_cand: dict[int, float] = {}
        for pos in d_idx:
            uid = int(active_ids_arr[pos])
            seed_cand[uid] = max(float(dense_scores[pos]), 0.0)
        for uid, l_cal in lex_cal.items():
            pos = int(id_to_pos[uid])
            d_val = max(float(dense_scores[pos]), 0.0) if pos >= 0 else 0.0
            boosted = d_val + 0.85 * l_cal
            if boosted > seed_cand.get(uid, 0.0):
                seed_cand[uid] = boosted

        ranked_seeds = sorted(seed_cand.items(), key=lambda kv: (-kv[1], kv[0]))
        max_seed_score = ranked_seeds[0][1] if ranked_seeds else 0.0

        # Empty-seed floor short-circuit (explicit abstain, never noisy pointers)
        if not ranked_seeds or max_seed_score < empty_seed_floor:
            dt = (time.perf_counter() - t0) * 1000.0
            res = OrientationResult(
                query=query,
                orientation_text=(
                    f"INSUFFICIENT_SIGNAL: No active Atlas units cleared the seed threshold "
                    f"(max_seed={max_seed_score:.3f} < {empty_seed_floor:.3f}) across {n_act} units. "
                    f"Try rephrasing with broader concepts or verify corpus coverage."
                ),
                pointers=(),
                pointer_roles=(),
                pointer_scores=(),
                sufficiency_score=0.0,
                partial=False,
                epoch_id=pinned_epoch,
                data_version=pinned_ver,
                funnel=FunnelTelemetry(n_act, 0, 0, 0, 0.0, 0, 0, 0, dt),
            )
            return res

        chosen_seeds = ranked_seeds[: min(n_seeds, frontier_cap)]
        # Sharp softmax temperature on seed weights to preserve top anchors cleanly
        s_max = chosen_seeds[0][1]
        seed_weights = {
            uid: math.exp(8.0 * (sc - s_max)) for uid, sc in chosen_seeds
        }
        seed_id_set = frozenset(seed_weights.keys())

        # 2. Bounded, latent-only truncated sparse diffusion via peers' atlas_transport.diffuse
        tr: Transport = diffuse(
            seed_weights,
            state.rows,
            active_set,
            alpha=alpha,
            steps=steps,
            cap=frontier_cap,
            max_degree=state.max_degree,
            edge_budget=edge_budget,
        )

        # 3. Calibrated frontier ranking with anchor-bridge pairing & near-duplicate suppression:
        #    (a) Compute direct evidence score + log-compressed multi-hop diffusion mass.
        #    (b) Compute explicit 1-hop bridge affinity from the top-3 strongest anchor seeds
        #        so crisp bridges from the primary anchor are not diluted across noisy tail seeds.
        #    (c) Apply mild latent MMR (near-duplicate suppression when z_i . z_j > 0.92) so
        #        small open budgets (k=6..12) don't waste slots on redundant copies of hop-1.
        frontier_ids = [uid for uid, _ in tr.frontier]
        frontier_mass = {uid: mass for uid, mass in tr.frontier}
        log_masses = {
            uid: math.log1p(float(frontier_mass.get(uid, 0.0)) * 200.0)
            for uid in frontier_ids
        }
        max_lmass = max(log_masses.values()) if log_masses else 1.0

        # Anchor-bridge bonus from top-3 strongest seeds' outgoing co-inspection edges
        # (Strictly disabled when steps <= 0 so seed-only ablations are 100% graph-free.)
        anchor_bridge: dict[int, float] = {}
        if steps > 0:
            top3_seeds = [uid for uid, _ in chosen_seeds[:3]]
            for rank_s, s_uid in enumerate(top3_seeds):
                s_decay = 1.0 / (1.0 + 0.35 * rank_s)
                row_s = state.rows.get(s_uid, {})
                if not row_s:
                    continue
                r_max = max(row_s.values())
                for dst, w_edge in row_s.items():
                    if dst not in active_set or dst == s_uid:
                        continue
                    val = s_decay * (float(w_edge) / max(float(r_max), 1e-9))
                    if val > anchor_bridge.get(dst, 0.0):
                        anchor_bridge[dst] = val

        direct_scores: dict[int, float] = {}
        rank_scores: dict[int, float] = {}
        for uid in frontier_ids:
            mv = state.multivec(uid)
            mv_max = float(np.max(mv @ q_raw))
            pos = int(id_to_pos[uid])
            d_cent = float(dense_scores[pos]) if pos >= 0 else 0.0
            l_val = lex_cal.get(uid, 0.0)
            norm_lmass = log_masses[uid] / max(max_lmass, 1e-12)
            ab_val = anchor_bridge.get(uid, 0.0)
            direct_scores[uid] = (
                0.45 * max(d_cent, 0.0)
                + 0.20 * max(mv_max, 0.0)
                + 0.35 * l_val
            )
            if steps <= 0:
                rank_scores[uid] = direct_scores[uid]
            else:
                rank_scores[uid] = (
                    0.45 * norm_lmass
                    + 0.35 * direct_scores[uid]
                    + 0.20 * ab_val
                )

        # Greedy latent diversity selection over frontier (suppresses near-duplicate copies)
        eff_quota = min(max(transport_quota, 0), k)
        base_pool = select_candidates(
            tr,
            rank_scores,
            seed_id_set,
            budget=min(len(frontier_ids), max(k * 2, k + 8)),
            transport_quota=min(eff_quota * 2, min(len(frontier_ids), max(k * 2, k + 8))),
            allow_partial=True,
        )
        # Ensure we pick top direct anchors AND top non-seed bridges without near-duplicate collapse
        ordered_pool = sorted(base_pool, key=lambda uid: (-rank_scores[uid], uid))
        selected_sorted: list[int] = []
        selected_vecs: list[np.ndarray] = []

        def _is_near_dup(uid: int, thresh: float = 0.92) -> bool:
            zv = state.z_for(uid)
            for sv in selected_vecs:
                if float(np.dot(zv, sv)) > thresh:
                    return True
            return False

        # First guarantee up to eff_quota strong non-seed bridges (from top-3 anchors / frontier)
        non_seed_pool = [
            uid for uid in ordered_pool if uid not in seed_id_set
        ]
        seed_pool = [uid for uid in ordered_pool if uid in seed_id_set]

        # Interleave: guarantee strong top direct anchors first, then strong non-seed bridges
        n_direct_first = min(len(seed_pool), max(1, k - eff_quota))
        for uid in seed_pool:
            if len(selected_sorted) >= n_direct_first:
                break
            if not _is_near_dup(uid):
                selected_sorted.append(uid)
                selected_vecs.append(state.z_for(uid))
        # Rank non-seed bridges by combined anchor-bridge + transport + direct score
        non_seed_ranked = sorted(
            non_seed_pool,
            key=lambda uid: (
                -(0.45 * anchor_bridge.get(uid, 0.0) + 0.35 * (log_masses[uid] / max(max_lmass, 1e-12)) + 0.20 * direct_scores[uid]),
                uid,
            ),
        )
        bridges_added = 0
        for uid in non_seed_ranked:
            if len(selected_sorted) >= k or bridges_added >= eff_quota:
                break
            if uid not in selected_sorted and not _is_near_dup(uid):
                selected_sorted.append(uid)
                selected_vecs.append(state.z_for(uid))
                bridges_added += 1
        for uid in ordered_pool:
            if len(selected_sorted) >= k:
                break
            if uid not in selected_sorted and not _is_near_dup(uid):
                selected_sorted.append(uid)
                selected_vecs.append(state.z_for(uid))
        # Backfill if near-dup filter left < k slots
        for uid in ordered_pool:
            if len(selected_sorted) >= k:
                break
            if uid not in selected_sorted:
                selected_sorted.append(uid)

        selected_sorted = sorted(selected_sorted, key=lambda uid: (-rank_scores[uid], uid))

        # Resolve verified pointers directly from snapshot table (never text-generated)
        ptrs = tuple(state.pointers[uid] for uid in selected_sorted)
        roles = tuple(
            "direct" if uid in seed_id_set else "bridge" for uid in selected_sorted
        )
        scores = tuple(float(rank_scores[uid]) for uid in selected_sorted)

        # Calibrated sufficiency signal (combines top seed strength + diffusion focus)
        top_mass = sum(frontier_mass.get(uid, 0.0) for uid in selected_sorted[:4])
        suff = float(
            max(0.0, min(1.0, 0.65 * min(max_seed_score / 0.65, 1.0) + 0.35 * top_mass))
        )
        dropped_total = float(sum(tr.dropped_mass))
        is_partial = bool(tr.partial or dropped_total > drop_warn_threshold)

        # Build concise, free-form planner orientation (ZERO raw file text read!)
        direct_srcs = Counter(
            p.source_id for p, r in zip(ptrs, roles) if r == "direct"
        )
        bridge_srcs = Counter(
            p.source_id for p, r in zip(ptrs, roles) if r == "bridge"
        )
        direct_summary = ", ".join(
            f"{src} ({cnt})" for src, cnt in direct_srcs.most_common(4)
        )
        bridge_summary = ", ".join(
            f"{src} ({cnt})" for src, cnt in bridge_srcs.most_common(4)
        )
        # Surface top shared rare corpus signals from selected latent signatures (latent-only!)
        sig_agg: Counter[str] = Counter()
        for uid in selected_sorted[:8]:
            for term, w in state.sparse_signatures[uid].items():
                sig_agg[term] += w
        clue_terms = [t for t, _ in sig_agg.most_common(6)]

        parts: list[str] = [
            f"Atlas e{pinned_epoch}.v{pinned_ver} ({n_act} active units): "
            f"surfaced {len(ptrs)} candidate spans "
            f"({sum(r == 'direct' for r in roles)} direct, "
            f"{sum(r == 'bridge' for r in roles)} cross-doc bridges; "
            f"sufficiency={suff:.2f})."
        ]
        if direct_summary:
            parts.append(f"Primary regions: {direct_summary}.")
        if bridge_summary:
            parts.append(
                f"Connected bridge targets (inspect alongside primary): {bridge_summary}."
            )
        if clue_terms:
            parts.append(f"Latent corpus terms in neighborhood: {', '.join(clue_terms)}.")
        if is_partial:
            parts.append(
                f"PARTIAL_FRONTIER: budget/pruning cap hit (dropped_mass={dropped_total:.2f})."
            )
        if suff < 0.35:
            parts.append(
                "LOW_CONFIDENCE: weak corpus match; broaden search or rephrase query."
            )

        dt = (time.perf_counter() - t0) * 1000.0
        funnel = FunnelTelemetry(
            n_active_units=n_act,
            n_seeds=len(seed_weights),
            frontier_size=len(tr.frontier),
            edges_examined=tr.edges_examined,
            dropped_mass_total=dropped_total,
            selected_total=len(ptrs),
            selected_direct_seeds=sum(r == "direct" for r in roles),
            selected_diffused_bridges=sum(r == "bridge" for r in roles),
            route_ms=dt,
        )
        result = OrientationResult(
            query=query,
            orientation_text=" ".join(parts),
            pointers=ptrs,
            pointer_roles=roles,
            pointer_scores=scores,
            sufficiency_score=suff,
            partial=is_partial,
            epoch_id=pinned_epoch,
            data_version=pinned_ver,
            funnel=funnel,
        )
        return result

    def orient(
        self,
        query: str,
        *,
        session_id: str | None = None,
        k: int = 16,
        n_seeds: int = 8,
        steps: int = 3,
        alpha: float = 0.45,
        frontier_cap: int = 512,
        edge_budget: int | None = 16384,
        transport_quota: int = 6,
        empty_seed_floor: float = 0.05,
        drop_warn_threshold: float = 0.35,
    ) -> OrientationResult:
        """Orient any agent harness strictly over the latent snapshot (zero raw reads).

        Every latent provider is bound to one immutable publication pin. Any
        head change retries the complete orientation once; a second change
        returns an empty-pointer churn abstention.
        """
        started = time.perf_counter()
        q_raw = self.encoder.encode_queries([query])[0]
        read = self._publication.read(
            lambda pin: self._orient_once(
                query,
                q_raw,
                pin.payload,
                k=k,
                n_seeds=n_seeds,
                steps=steps,
                alpha=alpha,
                frontier_cap=frontier_cap,
                edge_budget=edge_budget,
                transport_quota=transport_quota,
                empty_seed_floor=empty_seed_floor,
                drop_warn_threshold=drop_warn_threshold,
            )
        )
        if read.partial or read.value is None:
            state = read.pin.payload
            return OrientationResult(
                query=query,
                orientation_text=(
                    "ORIENTATION_ABORTED: Atlas changed during both pinned attempts; "
                    "retry the query against the current snapshot."
                ),
                pointers=(),
                pointer_roles=(),
                pointer_scores=(),
                sufficiency_score=0.0,
                partial=True,
                epoch_id=state.epoch_id,
                data_version=state.data_version,
                funnel=FunnelTelemetry(
                    state.n_active, 0, 0, 0, 0.0, 0, 0, 0,
                    (time.perf_counter() - started) * 1000.0,
                ),
            )
        return self._finalize_result(read.value, session_id=session_id)

    def _finalize_result(
        self, result: OrientationResult, *, session_id: str | None
    ) -> OrientationResult:
        """Apply per-session and reader effects only after publication accepts the pin."""
        if session_id is not None and result.pointers:
            selected = {p.unit_id for p in result.pointers}
            with self._session_lock:
                previous = self._sessions.get(session_id)
                if (previous is not None and previous[0] == result.epoch_id
                        and previous[1] == result.data_version):
                    seen = previous[2]
                    new_count = sum(uid not in seen for uid in selected)
                    seen.update(selected)
                else:
                    new_count = len(selected)
                    self._sessions[session_id] = (
                        result.epoch_id, result.data_version, set(selected)
                    )
                    if len(self._sessions) > 256:
                        oldest = next(iter(self._sessions))
                        if oldest != session_id:
                            del self._sessions[oldest]
            result = replace(
                result,
                orientation_text=(
                    result.orientation_text
                    + f" Session '{session_id}': {new_count}/{len(result.pointers)} new spans."
                ),
            )
        if self.reader_fn is not None and result.pointers:
            result = replace(
                result, orientation_text=self.reader_fn(result.query, result)
            )
        return result
