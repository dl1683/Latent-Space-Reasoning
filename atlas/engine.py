"""Public Latent Atlas engine — ONLY two jobs: orient() and maintain().

Zero raw file reads inside orient(). Zero cloud calls at serve time.
Calling agent harnesses open returned verified pointers directly with their own tools.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
import math
from pathlib import Path
import time
from typing import Any, Callable, Sequence

import numpy as np

from atlas_transport import Transport, diffuse, select_candidates

from .chunk import iter_directory_sources, tokenize_generic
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
        # Per-manifest-head cache: (snapshot, epoch_id, data_version, n_units) -> views
        self._pin_key: tuple[Any, ...] | None = None
        self._pin_views: tuple[frozenset[int], np.ndarray] | None = None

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
        report = self.snapshot.maintain(
            add_or_edit_sources=add_or_edit_sources,
            withdraw_sources=withdraw_sources,
            encoder=self.encoder if add_or_edit_sources else None,
            max_subspans=max_subspans,
            enrich=enrich,
            rotate_epoch=rotate_epoch,
            new_edge_scorer=new_edge_scorer,
        )
        # Invalidate stale session scratchpads on any manifest mutation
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

    def _pinned_views(
        self, snap: AtlasSnapshot, epoch_id: int, data_version: int, active_ids_arr: np.ndarray
    ) -> tuple[frozenset[int], np.ndarray]:
        """Return (active frozenset, int32 id_to_pos) cached per pinned manifest head.

        Caller must hold snap._lock. id_to_pos[uid] is the row of uid in the active
        z-matrix, or -1 for retired units.
        """
        n_units = len(snap.pointers)
        key = (snap, epoch_id, data_version, n_units, len(active_ids_arr))
        if self._pin_key is not None and self._pin_views is not None:
            k = self._pin_key
            if k[0] is snap and k[1:] == key[1:]:
                return self._pin_views
        id_to_pos = np.full(n_units, -1, dtype=np.int32)
        id_to_pos[active_ids_arr] = np.arange(len(active_ids_arr), dtype=np.int32)
        views = (frozenset(active_ids_arr.tolist()), id_to_pos)
        self._pin_key, self._pin_views = key, views
        return views

    def _orient_once(
        self,
        query: str,
        q_raw: np.ndarray,
        *,
        session_id: str | None,
        k: int,
        n_seeds: int,
        steps: int,
        alpha: float,
        frontier_cap: int,
        edge_budget: int | None,
        transport_quota: int,
        empty_seed_floor: float,
        drop_warn_threshold: float,
    ) -> tuple[OrientationResult, tuple[int, int]]:
        t0 = time.perf_counter()
        snap = self.snapshot

        # Pin one consistent manifest head (epoch_id, data_version)
        with snap._lock:
            pinned_epoch = snap.epoch_id
            pinned_ver = snap.data_version
            active_ids_arr, Z = snap._ensure_z_matrix()
            active_set, id_to_pos = self._pinned_views(
                snap, pinned_epoch, pinned_ver, active_ids_arr
            )

        n_act = len(active_ids_arr)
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
            return res, (pinned_epoch, pinned_ver)

        # 1. Compute hybrid seed scores: epoch-centered dense + capped rare-IDF sparse
        q_cent = snap.center_vector(q_raw)
        dense_scores = Z @ q_cent  # [n_act]

        # Sparse posting match (bounded, zero raw source reads)
        q_toks = tokenize_generic(query)
        q_sig = snap._compute_sparse_sig(q_toks)
        lex_hits: dict[int, float] = defaultdict(float)
        for term, wq in q_sig.items():
            plist = snap.postings.get(term)
            if not plist or len(plist) > snap.posting_df_cap:
                continue
            for uid in plist:
                if uid in active_set:
                    wu = snap._sparse_sigs[uid].get(term, 0.0)
                    if wu > 0.0:
                        lex_hits[uid] += wq * wu

        # Build hybrid seed pool: dense centered baseline + strictly additive rare-IDF boost
        # (never shrink dense scores when a unit also has a lexical hit!)
        top_d = min(max(n_seeds * 4, 32), n_act)
        if top_d < n_act:
            d_idx = np.argpartition(-dense_scores, top_d - 1)[:top_d]
        else:
            d_idx = np.arange(n_act)

        seed_cand: dict[int, float] = {}
        for pos in d_idx:
            uid = int(active_ids_arr[pos])
            seed_cand[uid] = max(float(dense_scores[pos]), 0.0)
        for uid, lsc in lex_hits.items():
            pos = int(id_to_pos[uid])
            d_val = max(float(dense_scores[pos]), 0.0) if pos >= 0 else 0.0
            boosted = d_val + 0.20 * min(float(lsc), 1.0)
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
            return res, (pinned_epoch, pinned_ver)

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
            snap.row_provider(),
            active_set,
            alpha=alpha,
            steps=steps,
            cap=frontier_cap,
            max_degree=snap.max_degree,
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
        top3_seeds = [uid for uid, _ in chosen_seeds[:3]]
        anchor_bridge: dict[int, float] = {}
        for rank_s, s_uid in enumerate(top3_seeds):
            s_decay = 1.0 / (1.0 + 0.35 * rank_s)
            row_s = snap.get_row(s_uid)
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
            mv = dequantize_multivec(snap._mv_q[uid], snap._mv_s[uid])
            mv_max = float(np.max(mv @ q_raw))
            pos = int(id_to_pos[uid])
            d_cent = float(dense_scores[pos]) if pos >= 0 else 0.0
            l_val = float(lex_hits.get(uid, 0.0))
            norm_lmass = log_masses[uid] / max(max_lmass, 1e-12)
            ab_val = anchor_bridge.get(uid, 0.0)
            direct_scores[uid] = (
                0.55 * max(d_cent, 0.0)
                + 0.25 * max(mv_max, 0.0)
                + 0.20 * min(l_val, 1.0)
            )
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
        )
        # Ensure we pick top direct anchors AND top non-seed bridges without near-duplicate collapse
        ordered_pool = sorted(base_pool, key=lambda uid: (-rank_scores[uid], uid))
        selected_sorted: list[int] = []
        selected_vecs: list[np.ndarray] = []

        def _is_near_dup(uid: int, thresh: float = 0.92) -> bool:
            zv = snap._z_epoch[uid]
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
                selected_vecs.append(snap._z_epoch[uid])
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
                selected_vecs.append(snap._z_epoch[uid])
                bridges_added += 1
        for uid in ordered_pool:
            if len(selected_sorted) >= k:
                break
            if uid not in selected_sorted and not _is_near_dup(uid):
                selected_sorted.append(uid)
                selected_vecs.append(snap._z_epoch[uid])
        # Backfill if near-dup filter left < k slots
        for uid in ordered_pool:
            if len(selected_sorted) >= k:
                break
            if uid not in selected_sorted:
                selected_sorted.append(uid)

        selected_sorted = sorted(selected_sorted, key=lambda uid: (-rank_scores[uid], uid))

        # Resolve verified pointers directly from snapshot table (never text-generated)
        ptrs = tuple(snap.pointers[uid] for uid in selected_sorted)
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

        # Optional session tracking (highlights newly surfaced leads across turns)
        new_in_session = len(selected_sorted)
        if session_id is not None:
            prev = self._sessions.get(session_id)
            if prev is not None and prev[0] == pinned_epoch and prev[1] == pinned_ver:
                seen = prev[2]
                new_in_session = sum(1 for uid in selected_sorted if uid not in seen)
                seen.update(selected_sorted)
            else:
                self._sessions[session_id] = (
                    pinned_epoch,
                    pinned_ver,
                    set(selected_sorted),
                )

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
            for term, w in snap._sparse_sigs[uid].items():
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
        if session_id is not None:
            parts.append(f"Session '{session_id}': {new_in_session}/{len(ptrs)} new spans.")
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
        # Optional Milestone 2 co-evolved local latent reader refinement
        if self.reader_fn is not None:
            refined = self.reader_fn(query, result)
            result = OrientationResult(
                query=result.query,
                orientation_text=refined,
                pointers=result.pointers,
                pointer_roles=result.pointer_roles,
                pointer_scores=result.pointer_scores,
                sufficiency_score=result.sufficiency_score,
                partial=result.partial,
                epoch_id=result.epoch_id,
                data_version=result.data_version,
                funnel=result.funnel,
            )
        return result, (pinned_epoch, pinned_ver)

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

        Enforces atomic withdrawal linearization: if any emitted candidate was
        withdrawn before response return, aborts emission and re-runs once on the
        latest committed manifest head.
        """
        q_raw = self.encoder.encode_queries([query])[0]
        for attempt in range(2):
            res, (ep, dv) = self._orient_once(
                query,
                q_raw,
                session_id=session_id,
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
            # Linearization check against latest committed manifest head
            with self.snapshot._lock:
                head_ep = self.snapshot.epoch_id
                head_dv = self.snapshot.data_version
                if head_ep == ep and head_dv == dv:
                    return res
                # Manifest changed mid-query: verify no returned unit was withdrawn
                if all(p.unit_id in self.snapshot.active_ids for p in res.pointers):
                    return res
            if attempt == 0:
                continue
        return res
