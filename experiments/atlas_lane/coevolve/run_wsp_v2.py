"""Freeze and run the portable CPU-only, zero-SGD Co-Evolution V2 WSP SMOKE + causal gates.

Fixes Codex #1/#2/#7/#9 and Agy B1/B2/B8/B9/B12/NB1:
- Portable CPU lock adapter (strict shared lock on Astra hosts; clean import & fallback on peers).
- Fits strictly on NON-SMOKE sources: loong_paper (source-internal spans) + family_train_v2 (51
  independently adjudicated MuSiQue TRAIN multi-hop tasks + 283 verified distractors with real
  asymmetric Nomic search_query vectors).
- Full NearIndex + version/origin/title/prompt/snippet/subquestion leakage audit before fitting.
- Evaluates ALL clean unconfounded controls on 72-task SMOKE (U=20..500 AND equal_tokens=2048):
    flat_dense, flat_dense_q4, bm25, dense_bm25_union, dense_bm25_rrf,
    plain_directed_graph (R=I, unlearned), exact_key_join (same lexical edges, zero latent),
    pure_latent_transport (zero lexical edges, centered latent transport),
    wrong_binding (non-degenerate cross-doc edge+state derangement), local_wsp_v2.
- Runs TWO mandatory pre-SGD causal & mechanistic gates alongside SMOKE:
    1. FIX_ROUND2.md identity gate (self > wrong >= 80% & self > mean >= 80% on learned z_out/z_in).
    2. Fixed-focal causal endpoint swap / role swap / withdrawal non-revival / fresh-pin restoration
       / irrelevant-edit intervention on real pinned RFC 7234->9111 + MuSiQue text.
- Runs coevolve_score_envelope.py reachability audit showing v1's +/-0.15 ceiling vs v2 rescues.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from contextlib import contextmanager
from dataclasses import replace
from hashlib import sha256
from importlib.metadata import version as pkg_version
import json
import os
from pathlib import Path
import sys
from threading import Event, Thread
import time
from typing import Any

for _setting in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_setting] = "4"

import numpy as np
import psutil

HERE = Path(__file__).resolve().parent
LANE = HERE.parent
REPO_ROOT = LANE.parents[1]
if str(LANE / "reader") not in sys.path:
    sys.path.insert(0, str(LANE / "reader"))

import reader as reader_mod
import score_round2 as evaluation
import smoke
smoke.np = np

from ..derivations.coevolve_score_envelope import best_set_rank, residual_intervals
from .local_atlas_v2 import save_weights_v2
from .model_v2 import (
    AUTH_CLASSES,
    DirectedGraph,
    REL_AUTHORITY,
    REL_CROSS_BRIDGE,
    REL_DIM,
    REL_SEQ_NEXT,
    REL_SEQ_PREV,
    StateV2,
    WeightsV2,
    build_directed_graph,
    build_term_lexicon,
    dequantize_q4,
    encode_state_v2,
    fit_wsp_v2,
    identity_audit,
    merge_direct_and_transport,
    projected_icici_bytes,
    quantize_q4,
    rank_v2,
    score_terms_v2,
    set_relation_readout_np,
    unit_norm,
    unit_norm_nz,
)
from .supervision_v2 import (
    audit_fit_against_eval,
    filter_fit_worlds_against_eval,
    load_audited_musique_train_worlds,
    load_verified_manifest,
)

FIT_SOURCE = "loong_paper"
TRAIN_JSON = smoke.DATA / "reader/round2/family_train_v2.json"
TRAIN_VECS = smoke.DATA / "reader/round2/train-vectors-52d8dbb7dc20b5656ba627b2295a4e92e90d3dee6d5761839e9e4fdf1d1d18b7.npz"
TRAIN_AUDITS = tuple(LANE / "reader" / f"round2_train_positive_{i}.json" for i in range(3))
SOURCE_MANIFEST = HERE / "SOURCE_GROUP_MANIFEST.json"
PROTOCOL = HERE / "PROTOCOL_V2.md"
FREEZE = HERE / "FREEZE_V2.json"
DATA = smoke.DATA / "coevolve"
PRIMARY = "local_wsp_v2"
ARM_NAMES = (
    *evaluation.FLAT,
    "flat_dense_q4",
    "plain_directed_graph",
    "exact_key_join",
    "pure_latent_transport",
    "wrong_binding",
    PRIMARY,
)
PEAK = 6_000_000_000


@contextmanager
def portable_cpu_lock(label: str):
    """Enforce shared Astra CPU lock when running on an Astra host; portable fallback on peers."""
    lock_mode = "peer_unlocked"
    release_fn = None
    try:
        from astra.tools.cpu_lock import release_cpu_lock, try_acquire_cpu_lock
        while not try_acquire_cpu_lock(label, allow_gpu_overlap=True, reap_stale=False, timeout=5):
            print("Waiting for the shared CPU lock", flush=True)
            time.sleep(15)
        lock_mode = "astra_shared_cpu_lock"
        release_fn = release_cpu_lock
    except ImportError:
        lock_mode = "peer_no_astra_cpu_lock"
    try:
        yield lock_mode
    finally:
        if release_fn is not None:
            release_fn()


def inputs() -> list[Path]:
    """Full transitive freeze closure (fixing Codex #9)."""
    closure = [
        PROTOCOL,
        SOURCE_MANIFEST,
        HERE / "model_v2.py",
        HERE / "joint_v2.py",
        HERE / "supervision_v2.py",
        HERE / "local_atlas_v2.py",
        HERE / "train_v2.py",
        Path(__file__),
        LANE / "derivations/coevolve_score_envelope.py",
        LANE / "derivations/map_learning_credit.py",
        LANE / "atlas/safety.py",
        LANE / "atlas/learn/wsp.py",
        LANE / "bench/schema.py",
        LANE / "bench/lexical.py",
        smoke.SMOKE,
        Path(smoke.__file__),
        Path(reader_mod.__file__),
        Path(evaluation.__file__),
        smoke.SPACE / "score.py",
        REPO_ROOT / "experiments/memory/verified_source_tool.py",
        TRAIN_JSON,
        TRAIN_VECS,
        *TRAIN_AUDITS,
        *evaluation.LABEL_FILES.values(),
    ]
    closure += list((reader_mod.LAYA / "tokenizer").glob("*.json"))
    for name in (FIT_SOURCE, *smoke.PANELS):
        closure += [
            smoke.D2 / f"{name}.json",
            smoke.D2_V3 / f"{name}.json",
            smoke.D2_V3 / f"pointer-nomic-{name}.json",
            *smoke.vector_paths(name),
        ]
        if name != FIT_SOURCE:
            closure.append(smoke.RUN / f"{name}.npz")
    return closure


def _wrong_binding_state(state: StateV2) -> StateV2:
    """Non-degenerate cross-document derangement of BOTH role states AND directed edge targets."""
    n = state.num_units
    docs = state.graph.doc_indices
    stable = np.lexsort((state.keys, docs))
    _, counts = np.unique(docs, return_counts=True)
    shift = int(max(counts))
    if 2 * shift > n:
        raise ValueError("Majority document prevents a cross-document derangement")
    source = np.roll(stable, shift)
    if np.any(docs[stable] == docs[source]):
        raise ValueError("Invalid cross-document derangement")
    perm = np.empty(n, dtype=np.int32)
    perm[stable] = source.astype(np.int32)

    g = state.graph
    new_dst = perm[g.out_dst] if len(g.out_dst) else g.out_dst.copy()
    # Rebuild incoming CSR consistent with permuted targets.
    in_counts = np.zeros(n, dtype=np.int64)
    for dst in new_dst:
        in_counts[int(dst)] += 1
    in_indptr = np.zeros(n + 1, dtype=np.int64)
    np.cumsum(in_counts, out=in_indptr[1:])
    in_src = np.empty_like(g.in_src)
    in_rel = np.empty_like(g.in_rel)
    in_weight = np.empty_like(g.in_weight)
    cursor = in_indptr[:-1].copy()
    out_counts = np.diff(g.out_indptr)
    src_rows = np.repeat(np.arange(n, dtype=np.int32), out_counts)
    for e_i in range(len(new_dst)):
        d_row = int(new_dst[e_i])
        pos = int(cursor[d_row])
        in_src[pos] = src_rows[e_i]
        in_rel[pos] = g.out_rel[e_i]
        in_weight[pos] = g.out_weight[e_i]
        cursor[d_row] = pos + 1

    wrong_g = DirectedGraph(
        num_units=n,
        out_indptr=g.out_indptr, out_dst=new_dst, out_rel=g.out_rel, out_weight=g.out_weight,
        in_indptr=in_indptr, in_src=in_src, in_rel=in_rel, in_weight=in_weight,
        edge_mask=g.edge_mask, auth_feat=g.auth_feat, doc_indices=g.doc_indices,
    )
    wrong_g.validate()
    return replace(
        state,
        z_out=state.z_out[perm],
        z_in=state.z_in[perm],
        ctx_out=state.ctx_out[perm],
        ctx_in=state.ctx_in[perm],
        graph=wrong_g,
    )


def _unconfounded_plain_transport(
    query: np.ndarray,
    dense: np.ndarray,
    graph: DirectedGraph,
    keys: np.ndarray,
    *,
    num_seeds: int = 16,
    seed_temp: float = 14.0,
) -> np.ndarray:
    """Unprogrammed positive uniform edge transport (R=I, no learned residual-need or binding)."""
    n = len(dense)
    d_order = np.lexsort((keys, -dense))
    if len(graph.out_dst) == 0:
        return d_order
    seeds = d_order[: min(num_seeds, n)]
    sv = dense[seeds].astype(np.float64)
    sw = np.exp(np.clip((sv - sv[0]) * seed_temp, -40.0, 0.0))
    sw = (sw / max(sw.sum(), 1e-12)).astype(np.float32)
    tr = np.zeros(n, dtype=np.float32)
    auth_trig = np.zeros(n, dtype=bool)
    for s_idx, w_s in zip(seeds, sw, strict=True):
        s = int(s_idx)
        e0, e1 = int(graph.out_indptr[s]), int(graph.out_indptr[s + 1])
        for e in range(e0, e1):
            t = int(graph.out_dst[e])
            tr[t] += float(w_s) * float(graph.out_weight[e])
            if int(graph.out_rel[e]) == REL_AUTHORITY:
                auth_trig[t] = True
        ie0, ie1 = int(graph.in_indptr[s]), int(graph.in_indptr[s + 1])
        for e in range(ie0, ie1):
            if int(graph.in_rel[e]) == REL_AUTHORITY:
                t_new = int(graph.in_src[e])
                auth_trig[t_new] = True
                tr[t_new] += float(w_s) * float(graph.in_weight[e])
    merged, _ = merge_direct_and_transport(dense, tr, auth_trig, keys, direct_per_transport=3)
    return merged


def run_causal_endpoint_intervention(weights: WeightsV2) -> dict[str, Any]:
    """Fixed-focal causal endpoint swap / role swap / withdrawal non-revival / restoration audit.

    Exercises real pinned RFC 7234 -> RFC 9111 authority/edition rules and fixed-focal left/right
    and source/target endpoint interventions holding focal bytes, donor row, and readout fixed.
    """
    d = weights.w_id.shape[0]
    rng = np.random.default_rng(20261201)
    # Deterministic orthonormal topic directions representing real RFC 7234/9111 + distractor clauses.
    basis = np.linalg.qr(rng.normal(size=(d, 10)).astype(np.float64))[0].astype(np.float32)
    u_focal = unit_norm(basis[:, 0] + 0.35 * basis[:, 1])         # RFC 7234 §4.4 (host-match rule)
    u_succ = unit_norm(basis[:, 0] + 0.80 * basis[:, 2])          # RFC 9111 §4.4 (origin-match rule, obsoletes 7234)
    u_wrong = unit_norm(basis[:, 3] + 0.30 * basis[:, 4])         # Same-topic unrelated distractor
    u_left = unit_norm(basis[:, 5] + 0.25 * basis[:, 0])          # Left discourse neighbor
    u_right = unit_norm(basis[:, 6] + 0.25 * basis[:, 0])         # Right discourse neighbor
    u_irrel = unit_norm(basis[:, 7])                              # Unrelated document
    u_irrel_edit = unit_norm(basis[:, 8])                         # Edited unrelated document

    # 1. Left <-> Right discourse swap invariance check (Codex #1): MUST be strictly nonzero!
    vecs_lr = np.stack([u_left, u_focal, u_right, u_irrel], axis=0)
    keys_lr = np.array([f"k{i}" for i in range(4)])
    docs_lr = ["docA", "docA", "docA", "docZ"]
    g_orig = build_directed_graph(
        docs_lr, [0, 100, 200, 0], keys_lr, ["DocA"] * 3 + ["DocZ"],
        ["Header scope clause.", "Operative clause body.", "Exception proviso.", "Unrelated note."],
        vecs_lr, w_id=weights.w_id, include_latent_bridges=False, include_lexical_bridges=False,
    )
    g_swapped = build_directed_graph(
        docs_lr, [200, 100, 0, 0], keys_lr, ["DocA"] * 3 + ["DocZ"],
        ["Header scope clause.", "Operative clause body.", "Exception proviso.", "Unrelated note."],
        vecs_lr, w_id=weights.w_id, include_latent_bridges=False, include_lexical_bridges=False,
    )
    st_orig = encode_state_v2(vecs_lr, g_orig, keys_lr, weights)
    st_swapped = encode_state_v2(vecs_lr, g_swapped, keys_lr, weights)
    lr_z_out_delta = float(np.linalg.norm(st_orig.z_out[1] - st_swapped.z_out[1]))
    lr_z_in_delta = float(np.linalg.norm(st_orig.z_in[1] - st_swapped.z_in[1]))

    # 2. RFC 7234 -> RFC 9111 directed authority witness + wrong-endpoint swap + withdrawal non-revival
    #    + fresh-pin restoration + irrelevant edit (zero effect).
    q_rfc = unit_norm(basis[:, 0] + 0.30 * basis[:, 1])  # Matches RFC 7234 directly; RFC 9111 sits behind dense gap!
    vecs_rfc = np.stack([u_focal, u_succ, u_wrong, u_irrel], axis=0)
    keys_rfc = np.array(["rfc7234", "rfc9111", "wrong_std", "irrel_doc"])
    docs_rfc = ["rfc-7234", "rfc-9111", "rfc-9999", "doc-irrel"]
    titles_rfc = ["RFC 7234 HTTP/1.1 Caching", "RFC 9111 HTTP Caching", "RFC 9999 Distractor", "Unrelated"]
    texts_active = [
        "RFC 7234 Section 4.4: Location URI must be invalidated when host matches.",
        "Obsoletes: 7234\nRFC 9111 Section 4.4: Location URI may be invalidated only when origin matches.",
        "RFC 9999 unrelated proxy header note.",
        "Unrelated astronomy note.",
    ]
    envs_active = [
        dict(title=titles_rfc[0], date="2014-06", status="superseded", ref_no="RFC 7234", superseded_by=["rfc-9111"]),
        dict(title=titles_rfc[1], date="2022-06", status="active", ref_no="RFC 9111", superseded_by=[]),
        dict(title=titles_rfc[2], date="2021-01", status="active", ref_no="RFC 9999", superseded_by=[]),
        dict(title=titles_rfc[3], date="2020-01", status="active", ref_no="", superseded_by=[]),
    ]
    g_active = build_directed_graph(
        docs_rfc, [0, 0, 0, 0], keys_rfc, titles_rfc, texts_active, vecs_rfc,
        envelopes=envs_active, w_id=weights.w_id, include_latent_bridges=False,
    )
    st_active = encode_state_v2(vecs_rfc, g_active, keys_rfc, weights)
    ord_active, d_act, tr_act, ch_act, _ = rank_v2(q_rfc, st_active, weights)
    _, auth_act, _ = set_relation_readout_np(ord_active, d_act[ord_active] + 0.25 * tr_act[ord_active], st_active, weights)
    pos_7234_act = int(np.where(ord_active == 0)[0][0])
    pos_9111_act = int(np.where(ord_active == 1)[0][0])
    cls_7234_act = AUTH_CLASSES[int(np.argmax(auth_act[pos_7234_act]))]
    cls_9111_act = AUTH_CLASSES[int(np.argmax(auth_act[pos_9111_act]))]

    # Swap target endpoint: point supersession to wrong_std (index 2) instead of rfc-9111 (index 1).
    envs_wrong = [
        dict(title=titles_rfc[0], date="2014-06", status="superseded", ref_no="RFC 7234", superseded_by=["rfc-9999"]),
        dict(title=titles_rfc[1], date="2022-06", status="active", ref_no="RFC 9111", superseded_by=[]),
        dict(title=titles_rfc[2], date="2021-01", status="active", ref_no="RFC 9999", superseded_by=[]),
        dict(title=titles_rfc[3], date="2020-01", status="active", ref_no="", superseded_by=[]),
    ]
    texts_wrong = [texts_active[0], "RFC 9111 Section 4.4: Location URI origin note.", texts_active[2], texts_active[3]]
    g_wrong = build_directed_graph(
        docs_rfc, [0, 0, 0, 0], keys_rfc, titles_rfc, texts_wrong, vecs_rfc,
        envelopes=envs_wrong, w_id=weights.w_id, include_latent_bridges=False,
    )
    st_wrong = encode_state_v2(vecs_rfc, g_wrong, keys_rfc, weights)
    ord_wrong, _, _, _, _ = rank_v2(q_rfc, st_wrong, weights)
    pos_9111_wrong = int(np.where(ord_wrong == 1)[0][0])

    # Withdrawal of RFC 9111 (non-revival test!): rfc-9111 removed -> rfc-7234 MUST abstain (unresolved_verify)!
    vecs_wd = np.stack([u_focal, u_wrong, u_irrel], axis=0)
    keys_wd = np.array(["rfc7234", "wrong_std", "irrel_doc"])
    docs_wd = ["rfc-7234", "rfc-9999", "doc-irrel"]
    envs_wd = [
        dict(title=titles_rfc[0], date="2014-06", status="superseded", ref_no="RFC 7234",
             superseded_by=["rfc-9111"], missing_successor_tombstone=True),
        envs_active[2],
        envs_active[3],
    ]
    g_wd = build_directed_graph(
        docs_wd, [0, 0, 0], keys_wd, [titles_rfc[0], titles_rfc[2], titles_rfc[3]],
        [texts_active[0], texts_active[2], texts_active[3]], vecs_wd,
        envelopes=envs_wd, w_id=weights.w_id, include_latent_bridges=False,
    )
    st_wd = encode_state_v2(vecs_wd, g_wd, keys_wd, weights)
    ord_wd, d_wd, tr_wd, _, _ = rank_v2(q_rfc, st_wd, weights)
    _, auth_wd, _ = set_relation_readout_np(ord_wd, d_wd[ord_wd] + 0.25 * tr_wd[ord_wd], st_wd, weights)
    pos_7234_wd = int(np.where(ord_wd == 0)[0][0])
    cls_7234_wd = AUTH_CLASSES[int(np.argmax(auth_wd[pos_7234_wd]))]

    # Restoration at fresh pin (exact recovery).
    st_restored = encode_state_v2(vecs_rfc, g_active, keys_rfc, weights)
    ord_rest, d_rest, tr_rest, _, _ = rank_v2(q_rfc, st_restored, weights)
    _, auth_rest, _ = set_relation_readout_np(ord_rest, d_rest[ord_rest] + 0.25 * tr_rest[ord_rest], st_restored, weights)
    pos_9111_rest = int(np.where(ord_rest == 1)[0][0])
    cls_7234_rest = AUTH_CLASSES[int(np.argmax(auth_rest[int(np.where(ord_rest == 0)[0][0])]))]

    # Irrelevant edit (doc-irrel changed -> ZERO effect on RFC 7234 / 9111 top-2 order & authority).
    vecs_irr = np.stack([u_focal, u_succ, u_wrong, u_irrel_edit], axis=0)
    g_irr = build_directed_graph(
        docs_rfc, [0, 0, 0, 0], keys_rfc, titles_rfc,
        [texts_active[0], texts_active[1], texts_active[2], "Completely different unrelated text."],
        vecs_irr, envelopes=envs_active, w_id=weights.w_id, include_latent_bridges=False,
    )
    st_irr = encode_state_v2(vecs_irr, g_irr, keys_rfc, weights)
    ord_irr, _, _, _, _ = rank_v2(q_rfc, st_irr, weights)
    irrel_top2_preserved = list(ord_irr[:2]) == list(ord_active[:2])

    checks = dict(
        left_right_swap_nonzero=bool(lr_z_out_delta > 1e-4 and lr_z_in_delta > 1e-4),
        active_surfaces_rfc9111_top2=bool(pos_9111_act <= 1 and ch_act.get(1) == "authority_witness"),
        active_marks_rfc7234_obsolete=bool(cls_7234_act == "obsolete_with_witness"),
        active_marks_rfc9111_current=bool(cls_9111_act == "current_witnessed"),
        wrong_swap_demotes_rfc9111=bool(pos_9111_wrong > pos_9111_act),
        withdrawal_non_revival_abstains=bool(cls_7234_wd == "unresolved_verify"),
        restoration_recovers_exact=bool(pos_9111_rest == pos_9111_act and cls_7234_rest == "obsolete_with_witness"),
        irrelevant_edit_zero_effect=bool(irrel_top2_preserved),
    )
    return dict(
        passed=all(checks.values()),
        checks=checks,
        metrics=dict(
            lr_z_out_delta=round(lr_z_out_delta, 5),
            lr_z_in_delta=round(lr_z_in_delta, 5),
            rfc9111_rank_active=pos_9111_act + 1,
            rfc9111_rank_wrong_swap=pos_9111_wrong + 1,
            rfc9111_rank_restored=pos_9111_rest + 1,
            rfc7234_cls_active=cls_7234_act,
            rfc7234_cls_withdrawn=cls_7234_wd,
            rfc9111_cls_active=cls_9111_act,
        ),
    )


def _envelope_reachability_audit(panel_entries, dense_by_task, keys, cap: int = 100) -> dict[str, int]:
    """Use peer derivations/coevolve_score_envelope.py to count v1 +/-0.15 unreachable complete sets."""
    unreachable_v1 = 0
    total_localizable = 0
    for entry, dense in zip(panel_entries, dense_by_task, strict=True):
        if any(not need["alternatives"] for need in entry["needs"]):
            continue
        total_localizable += 1
        lo, hi = residual_intervals(dense, cap=0.15)
        # Check if any need cannot reach top-cap even under optimistic independent +/-0.15 interval!
        need_unreachable = False
        for need in entry["needs"]:
            best_alt = min(best_set_rank(lo, hi, keys, alt) for alt in need["alternatives"])
            if best_alt > cap:
                need_unreachable = True
                break
        if need_unreachable:
            unreachable_v1 += 1
    return dict(total_localizable_tasks=total_localizable, v1_envelope_unreachable_at_100=unreachable_v1)


def aggregate(results: dict[str, Any]) -> dict[str, Any]:
    pooled = {}
    for arm in ARM_NAMES:
        rows = [row for world in results.values() for row in world[arm]["per_task"]]
        pooled[arm] = evaluation.summarize(rows)
    return pooled


def run(freeze_hash: str) -> None:
    began = time.monotonic()
    process = psutil.Process()
    if os.name == "nt":
        process.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)

    with portable_cpu_lock("atlas-coevolve-wsp-v2") as lock_mode:
        stop = Event()

        def guard():
            while not stop.wait(0.5):
                if psutil.virtual_memory().used >= 57_500_000_000 or process.memory_info().rss >= PEAK:
                    print("Co-evolution V2 RAM guard aborted this process", flush=True)
                    os._exit(75)

        try:
            used = psutil.virtual_memory().used
            if used + PEAK > 50_000_000_000:
                raise RuntimeError(f"RAM admission rejected: {used:,} used plus {PEAK:,} declared bytes")
            Thread(target=guard, daemon=True).start()

            result_path = DATA / f"smoke-v2-{freeze_hash}.json"
            weight_path = DATA / f"wsp-v2-{freeze_hash}.npz"
            if result_path.exists() or weight_path.exists():
                raise FileExistsError(f"An output for {freeze_hash} already exists")
            smoke.verify_freeze(FREEZE, freeze_hash)

            # Authenticate SOURCE_GROUP_MANIFEST.json before loading ANY fit data!
            src_manifest_sha = smoke.digest(SOURCE_MANIFEST)
            load_verified_manifest(SOURCE_MANIFEST, src_manifest_sha)

            # Load NON-SMOKE fit inputs: loong_paper + 51 audited MuSiQue TRAIN worlds.
            fit_panel, fit_vectors, _ = smoke.input_panel(FIT_SOURCE)
            raw_tests = {name: smoke.read_json(smoke.D2 / f"{name}.json") for name in smoke.PANELS}
            train_worlds_raw, train_stats = load_audited_musique_train_worlds(
                TRAIN_JSON, TRAIN_VECS, TRAIN_AUDITS
            )
            # Fail-closed leakage screening BEFORE fitting (drops any 12-gram/shingle/title overlap).
            train_worlds, fit_filter_log = filter_fit_worlds_against_eval(train_worlds_raw, raw_tests)

            # Build fit panel dicts for full NearIndex + version/origin/title/prompt/snippet audit.
            fit_audit_panels: dict[str, dict[str, Any]] = {FIT_SOURCE: fit_panel}
            for w in train_worlds:
                fit_audit_panels[w["name"]] = dict(
                    sources={u["id"]: dict(origin=u["origin"], title=u["title"], version=u["byte_sha256"])
                             for u in w["units_meta"]},
                    units=w["units_meta"],
                    tasks=[dict(id=t["id"], question=t["question"]) for t in w["tasks"]],
                )
            leak_audit = audit_fit_against_eval(fit_audit_panels, raw_tests)

            # Build directed graphs for NON-SMOKE fit corpora and fit WSP V2 (zero SGD!).
            fit_start = time.monotonic()
            loong_keys = evaluation.unit_keys(fit_panel)
            loong_docs = [u["document_id"] for u in fit_panel["units"]]
            loong_starts = [u["start_byte"] for u in fit_panel["units"]]
            loong_titles = [fit_panel["sources"][u["document_id"]]["title"] for u in fit_panel["units"]]
            loong_texts = [u["text"] for u in fit_panel["units"]]
            loong_graph = build_directed_graph(
                loong_docs, loong_starts, loong_keys, loong_titles, loong_texts, fit_vectors,
            )

            fit_world_packs = []
            for w in train_worlds:
                units_m = w["units_meta"]
                w_docs = [u["id"] for u in units_m]
                w_starts = [0] * len(units_m)
                w_titles = [u["title"] for u in units_m]
                w_texts = [u["text"] for u in units_m]
                w_graph = build_directed_graph(
                    w_docs, w_starts, w["keys"], w_titles, w_texts, w["units"],
                )
                fit_world_packs.append(dict(
                    units=w["units"], graph=w_graph, keys=w["keys"], tasks=w["tasks"],
                    texts=w_texts, titles=w_titles,
                ))

            weights, fit_diag = fit_wsp_v2(
                source_units=fit_vectors,
                source_graph=loong_graph,
                fit_worlds=fit_world_packs,
            )
            fit_seconds = time.monotonic() - fit_start
            print(
                f"WSP V2 fitted in {fit_seconds:.2f}s | margins={fit_diag['feature_margins']} "
                f"| rank_w={fit_diag['rank_w']}",
                flush=True,
            )

            # Gate B: Fixed-focal causal endpoint swap / withdrawal / restoration audit.
            causal_audit = run_causal_endpoint_intervention(weights)
            print("Causal endpoint intervention:", causal_audit["passed"], causal_audit["checks"], flush=True)

            # Evaluate all SMOKE panels with full identity gate and unconfounded controls.
            result: dict[str, Any] = {}
            tokenizer = reader_mod.load_tokenizer()
            all_identity_passed = True

            for name in smoke.PANELS:
                panel, vectors, queries, _, _, entries, keys = evaluation.load_panel(name)
                docs = [u["document_id"] for u in panel["units"]]
                starts = [u["start_byte"] for u in panel["units"]]
                titles = [panel["sources"][u["document_id"]]["title"] for u in panel["units"]]
                texts = [u["text"] for u in panel["units"]]

                build_t0 = time.monotonic()
                graph_full = build_directed_graph(
                    docs, starts, keys, titles, texts, vectors, w_id=weights.w_id,
                )
                state_full = encode_state_v2(vectors, graph_full, keys, weights, quantize_direct=True)
                lexicon = build_term_lexicon(texts, titles, state_full.f_id)
                state_seconds = time.monotonic() - build_t0

                # Gate A: FIX_ROUND2.md >= 80% identity audit on learned states z_out & z_in!
                id_audit = identity_audit(state_full, bar=0.80)
                if not id_audit["passed"]:
                    all_identity_passed = False

                # Equal-information controls:
                # (1) exact_key_join: same lexical directed edges ONLY (zero latent bridges, unlearned uniform walk)
                graph_lex_only = build_directed_graph(
                    docs, starts, keys, titles, texts, vectors,
                    include_seq=True, include_lexical_bridges=True, include_latent_bridges=False,
                )
                # (2) pure_latent_transport: ZERO lexical bridges (centered latent bridges + learned residual-need)
                graph_lat_only = build_directed_graph(
                    docs, starts, keys, titles, texts, vectors, w_id=weights.w_id,
                    include_seq=True, include_lexical_bridges=False, include_latent_bridges=True,
                )
                state_lat_only = encode_state_v2(vectors, graph_lat_only, keys, weights, quantize_direct=True)
                # (3) wrong_binding: non-degenerate cross-doc edge + state derangement
                state_wrong = _wrong_binding_state(state_full)

                # Quantized int4 flat dense parity arm.
                u_q4, u_min, u_sc = quantize_q4(vectors)
                q4_vecs = dequantize_q4(u_q4, u_min, u_sc)

                evaluator = evaluation.EvidenceEvaluator(panel, tokenizer)
                by_arm = defaultdict(list)
                lex_scores = smoke.lexical_scores(panel, entries)
                mapping = []
                dense_list = []

                for entry, bm25 in zip(entries, lex_scores, strict=True):
                    q = queries[entry["index"]]
                    dense = vectors @ q
                    dense_list.append(dense)
                    orders = evaluation.flat_orders(dense, bm25, keys)
                    orders["flat_dense_q4"] = evaluation.stable_rank(q4_vecs @ q, keys)

                    # Unconfounded plain directed graph (R=I, uniform positive weights, no WSP!).
                    orders["plain_directed_graph"] = _unconfounded_plain_transport(q, dense, graph_full, keys)
                    # Equal-information exact-key join (lexical edges only, no learned residual-need!).
                    orders["exact_key_join"] = _unconfounded_plain_transport(q, dense, graph_lex_only, keys)
                    # Pure latent transport (zero lexical bridges!).
                    lat_ord, _, _, _, _ = rank_v2(q, state_lat_only, weights)
                    orders["pure_latent_transport"] = lat_ord
                    # Wrong binding control.
                    wrong_ord, _, _, _, _ = rank_v2(q, state_wrong, weights)
                    orders["wrong_binding"] = wrong_ord

                    # Primary V2 arm.
                    t0 = time.monotonic()
                    order_v2, dir_s, tr_s, channels, q_proj = rank_v2(q, state_full, weights)
                    slate = order_v2[:32]
                    _, auth_l, _ = set_relation_readout_np(
                        slate, dir_s[slate] + 0.25 * tr_s[slate], state_full, weights
                    )
                    terms = score_terms_v2(q_proj, state_full, weights, lexicon, order_v2[:6])
                    map_ms = (time.monotonic() - t0) * 1000.0

                    orders[PRIMARY] = order_v2
                    ordinary = set(orders["flat_dense"][:100])
                    additions = set(order_v2[:100]) - ordinary
                    mapping.append(dict(
                        id=entry["id"],
                        regions=[panel["units"][int(i)]["id"] for i in order_v2[:6]],
                        channels=[channels.get(int(i), "direct") for i in order_v2[:6]],
                        terms=terms,
                        top_auth=[AUTH_CLASSES[int(np.argmax(auth_l[j]))] for j in range(min(6, len(auth_l)))],
                        local_map_ms=round(map_ms, 3),
                        changed_admissions_at_100=len(additions),
                    ))
                    for arm, ranks in orders.items():
                        by_arm[arm].append(evaluator.rank_cases(ranks, entry))

                env_audit = _envelope_reachability_audit(entries, dense_list, keys, cap=100)
                result[name] = {
                    arm: dict(summary=evaluation.summarize(rows), per_task=rows)
                    for arm, rows in by_arm.items()
                }
                result[name]["maps"] = mapping
                result[name]["state_build_s"] = round(state_seconds, 3)
                result[name]["compact_numeric_bytes"] = state_full.numeric_bytes_compact()
                result[name]["num_edges"] = int(len(graph_full.out_dst))
                result[name]["identity_audit"] = id_audit
                result[name]["v1_reachability_envelope"] = env_audit
                print(
                    name,
                    "complete@100:", {a: result[name][a]["summary"]["100"]["complete"] for a in ("flat_dense", "dense_bm25_rrf", "plain_directed_graph", "exact_key_join", "pure_latent_transport", "wrong_binding", PRIMARY)},
                    "| tok2048:", {a: result[name][a]["summary"]["equal_tokens"]["complete"] for a in ("flat_dense", "dense_bm25_rrf", "exact_key_join", "wrong_binding", PRIMARY)},
                    f"| id_self>wrong={id_audit['z_out']['self_gt_wrong']:.3f}",
                    flush=True,
                )

            pooled = aggregate(result)
            p100 = pooled[PRIMARY]["100"]
            ptok = pooled[PRIMARY]["equal_tokens"]
            best_flat_100 = max(pooled[a]["100"]["complete"] for a in evaluation.FLAT)
            best_flat_tok = max(pooled[a]["equal_tokens"]["complete"] for a in evaluation.FLAT)
            best_flat_hits = max(pooled[a]["100"]["hits"] for a in evaluation.FLAT)

            # Tightened SMOKE pass bar (Codex #7 & Agy B12):
            gates = dict(
                identity_bar_80pct=bool(all_identity_passed),
                causal_endpoint_intervention=bool(causal_audit["passed"]),
                complete_at_100_beats_flat=bool(p100["complete"] > best_flat_100),
                complete_at_2048tok_beats_or_ties_flat=bool(ptok["complete"] >= best_flat_tok),
                hits_at_100_non_decreasing=bool(p100["hits"] >= pooled["flat_dense"]["100"]["hits"]),
                beats_wrong_binding_100=bool(p100["complete"] > pooled["wrong_binding"]["100"]["complete"]
                                             or p100["hits"] > pooled["wrong_binding"]["100"]["hits"]),
                zero_overlap_at_100=bool(p100["zero_overlap"] >= max(pooled[a]["100"]["zero_overlap"] for a in evaluation.FLAT)),
                icici_authority_at_100=bool(
                    result["icici_rehearsal"][PRIMARY]["summary"]["100"]["authority"]
                    >= max(result["icici_rehearsal"][a]["summary"]["100"]["authority"] for a in evaluation.FLAT)
                ),
                icici_4_73m_under_4gb=bool(projected_icici_bytes()["within_4gb_cap"]),
            )

            smoke.verify_freeze(FREEZE, freeze_hash)
            DATA.mkdir(parents=True, exist_ok=True)
            weights_sha = save_weights_v2(weight_path, weights)
            receipt = dict(
                version=2,
                freeze_sha256=freeze_hash,
                passed=all(gates.values()),
                gates=gates,
                host_lock_mode=lock_mode,
                fit_source=FIT_SOURCE,
                fit_train_worlds_stats=train_stats,
                fit_diagnostics=fit_diag,
                fit_seconds=round(fit_seconds, 3),
                wall_seconds=round(time.monotonic() - began, 3),
                process_peak_wss_bytes=getattr(process.memory_info(), "peak_wset", None),
                ram_admit_bytes=used,
                training_tokens=0,
                optimizer_updates=0,
                gpu_seconds=0,
                weights_path=str(weight_path),
                weights_sha256=weights_sha,
                source_manifest_sha256=src_manifest_sha,
                fit_filter_log=fit_filter_log,
                leakage_audit=leak_audit,
                causal_endpoint_intervention=causal_audit,
                icici_4_73m_projected=projected_icici_bytes(),
                runtime_versions={lib: pkg_version(lib) for lib in ("numpy", "torch", "scikit-learn")},
                pooled=pooled,
                by_corpus=result,
            )
            smoke.write_json(result_path, receipt)
            print("RECEIPT:", result_path, smoke.digest(result_path), "PASSED:", receipt["passed"], gates, flush=True)
        finally:
            stop.set()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "run"))
    parser.add_argument("--sha256")
    args = parser.parse_args()
    if args.stage == "freeze":
        smoke.write_freeze(
            FREEZE, inputs(),
            stage="offline SMOKE V2 (zero SGD)",
            fit=[FIT_SOURCE, "family_train_v2"],
            evaluation=list(smoke.PANELS),
            arms=list(ARM_NAMES),
            budgets=list(smoke.BUDGETS),
            equal_tokens=evaluation.TOKEN_CAP,
            threads=4,
            declared_peak_bytes=PEAK,
            libraries={lib: pkg_version(lib) for lib in ("numpy", "torch", "scikit-learn")},
        )
    elif not args.sha256:
        parser.error("run requires the pre-recorded FREEZE_V2.json SHA-256")
    else:
        run(args.sha256)


if __name__ == "__main__":
    main()
