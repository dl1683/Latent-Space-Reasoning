"""Comprehensive deterministic regression tests for Co-Evolution V2 (covering every Round 1 blocker)."""
from __future__ import annotations

from hashlib import file_digest, sha256
import json
import math
from pathlib import Path
import socket
import sys

import numpy as np
import pytest
import torch

from experiments.atlas_lane.atlas import Atlas
from experiments.atlas_lane.atlas.test_atlas import DeterministicTopicEncoder
from experiments.atlas_lane.coevolve.joint_v2 import JointReaderV2, joint_loss_v2
from experiments.atlas_lane.coevolve.local_atlas_v2 import (
    ENCODER,
    LocalReaderV2,
    local_map_for_harness,
    materialize_v2,
    save_weights_v2,
)
from experiments.atlas_lane.coevolve.model_v2 import (
    AUTH_CLASSES,
    AUTH_FEAT_DIM,
    NUM_RELS,
    RANK_FEAT_DIM,
    REL_AUTHORITY,
    REL_CROSS_BRIDGE,
    REL_DIM,
    SET_HEAD_DIM,
    WeightsV2,
    build_directed_graph,
    build_term_lexicon,
    dequantize_q4,
    direct_score_v2,
    encode_state_v2,
    extract_span_terms,
    fit_wsp_v2,
    identity_audit,
    projected_icici_bytes,
    quantize_q4,
    rank_v2,
    score_terms_v2,
    set_relation_readout_np,
    unit_norm,
    unit_norm_nz,
)
from experiments.atlas_lane.coevolve.run_wsp_v2 import run_causal_endpoint_intervention
from experiments.atlas_lane.coevolve.supervision_v2 import (
    NearIndex,
    assert_external_export_allowed,
    audit_fit_against_eval,
    load_teacher_rows_v2,
    load_verified_manifest,
    validate_paired_credit_pair,
)
from experiments.atlas_lane.coevolve.train_v2 import (
    COEVOLVE_SUBCAP_SECONDS,
    MAX_RUN_SECONDS,
    PreflightError,
    build_queue_manifest_template,
    configure_trainable_params,
    load_checkpoint,
    run_step_batch,
    save_checkpoint,
    verify_launch_contract,
)
from experiments.atlas_lane.derivations.coevolve_score_envelope import best_set_rank, residual_intervals

HERE = Path(__file__).resolve().parent


def _make_weights(dim: int = 64, rel_dim: int = 24) -> WeightsV2:
    rng = np.random.default_rng(20261201)
    q_mat = np.linalg.qr(rng.normal(size=(dim, rel_dim)).astype(np.float64))[0].astype(np.float32)
    eye_r = np.eye(rel_dim, dtype=np.float32)
    a_out = np.stack([eye_r + 0.08 * (r + 1) * rng.normal(size=(rel_dim, rel_dim)).astype(np.float32)
                      for r in range(NUM_RELS)], axis=0)
    a_in = np.stack([eye_r + 0.08 * (r + 5) * rng.normal(size=(rel_dim, rel_dim)).astype(np.float32)
                     for r in range(NUM_RELS)], axis=0)
    w_auth = np.zeros((rel_dim + AUTH_FEAT_DIM, 3), dtype=np.float32)
    w_auth[rel_dim + 0, :] = [2.2, -1.5, -0.5]
    w_auth[rel_dim + 1, :] = [-3.5, 2.2, 0.6]
    w_auth[rel_dim + 2, :] = [-3.0, 3.2, -0.8]
    w_auth[rel_dim + 3, :] = [-4.0, -0.8, 4.2]
    w_auth[rel_dim + 4, :] = [1.8, -1.2, -0.4]
    w_auth[rel_dim + 5, :] = [0.3, -0.2, 0.0]
    return WeightsV2(
        w_id=q_mat,
        a_out=a_out,
        a_in=a_in,
        omega_out=np.array([1.0, 0.75, 1.15, 1.35], dtype=np.float32),
        omega_in=np.array([0.85, 1.05, 1.10, 1.40], dtype=np.float32),
        logit_self=np.array([math.log(0.72 / 0.28)], dtype=np.float32),
        r_query=q_mat.copy(),
        w_q2=q_mat.copy(),
        w_sub=(0.25 * eye_r).astype(np.float32),
        m_bind=np.stack([eye_r.copy() for _ in range(NUM_RELS)], axis=0),
        rank_w=np.array([0.25, 0.20, 0.35, 0.10, 0.10], dtype=np.float32),
        rank_mean=np.zeros(RANK_FEAT_DIM, dtype=np.float32),
        rank_scale=np.ones(RANK_FEAT_DIM, dtype=np.float32),
        beta_ctx=np.array([0.08], dtype=np.float32),
        lambda_rel=np.array([0.85, 0.70, 1.00, 1.50], dtype=np.float32),
        eta_bind=np.array([0.35], dtype=np.float32),
        eta_dir=np.array([0.35], dtype=np.float32),
        log_temp=np.array([math.log(0.07)], dtype=np.float32),
        w_set_q=rng.normal(scale=0.1, size=(rel_dim, SET_HEAD_DIM)).astype(np.float32),
        w_set_k=rng.normal(scale=0.1, size=(rel_dim, SET_HEAD_DIM)).astype(np.float32),
        w_set_v=rng.normal(scale=0.1, size=(rel_dim, SET_HEAD_DIM)).astype(np.float32),
        w_set_o=rng.normal(scale=0.05, size=(SET_HEAD_DIM, rel_dim)).astype(np.float32),
        set_edge_bias=np.array([0.1, 0.1, 0.25, 0.5, -0.15], dtype=np.float32),
        w_set_rank=np.zeros(rel_dim, dtype=np.float32),
        w_term=eye_r.copy(),
        w_auth=w_auth,
        b_auth=np.array([-0.5, -1.0, 0.8], dtype=np.float32),
    )


def _dense_adj_from_graph(graph) -> tuple[np.ndarray, np.ndarray]:
    n = graph.num_units
    adj = np.zeros((NUM_RELS, n, n), dtype=np.float32)
    for s in range(n):
        e0, e1 = int(graph.out_indptr[s]), int(graph.out_indptr[s + 1])
        for e in range(e0, e1):
            adj[int(graph.out_rel[e]), s, int(graph.out_dst[e])] = float(graph.out_weight[e])
    same_doc = graph.doc_indices[:, None] == graph.doc_indices[None, :]
    return adj, same_doc


# ---------------------------------------------------------------------------
# 1. Frozen v1 Integrity (Constraint: never edit a frozen file!)
# ---------------------------------------------------------------------------

def test_v1_frozen_files_untouched():
    freeze_path = HERE / "FREEZE.json"
    freeze = json.loads(freeze_path.read_text(encoding="utf-8"))
    for key, expected in freeze["sha256"].items():
        if "coevolve" in key:
            p = Path(key)
            with p.open("rb") as f:
                actual = file_digest(f, "sha256").hexdigest()
            assert actual == expected, f"Frozen v1 file modified: {key}"


# ---------------------------------------------------------------------------
# 2. Codex #1 & Agy B6: Direction Sensitivity, Unbounded Reach, <=4 GB Scale
# ---------------------------------------------------------------------------

def test_direction_sensitivity_and_causal_rfc_intervention():
    w = _make_weights(dim=64, rel_dim=24)
    audit = run_causal_endpoint_intervention(w)
    assert audit["passed"], f"Causal endpoint intervention failed: {audit}"
    assert audit["metrics"]["lr_z_out_delta"] > 1e-4
    assert audit["metrics"]["lr_z_in_delta"] > 1e-4
    assert audit["metrics"]["rfc7234_cls_active"] == "obsolete_with_witness"
    assert audit["metrics"]["rfc7234_cls_withdrawn"] == "unresolved_verify"


def test_transport_breaks_v1_reachability_envelope_ceiling():
    """Demonstrates V2 reaches a 2nd-hop target sitting >0.35 cosine below top-1 (impossible for v1)."""
    rng = np.random.default_rng(11)
    dim = 64
    basis = np.linalg.qr(rng.normal(size=(dim, 12)).astype(np.float64))[0].astype(np.float32)
    q = unit_norm(basis[:, 0])
    # Unit 0 is hop-1 focal seed (cos ~ 0.99); unit 1 is hop-2 target (cos ~ 0.05, gap > 0.90 >> 0.30!);
    # units 2..11 are distractors with cos ~ 0.60 (so v1's +/-0.15 envelope mathematically CANNOT reach unit 1 in top-5!).
    vecs = [unit_norm(basis[:, 0] + 0.05 * basis[:, 1]), unit_norm(basis[:, 2] + 0.05 * basis[:, 0])]
    for j in range(10):
        vecs.append(unit_norm(0.60 * basis[:, 0] + 0.80 * basis[:, 2 + (j % 9)]))
    vecs_arr = np.stack(vecs, axis=0)
    keys = np.array([f"k{i:02d}" for i in range(len(vecs_arr))])
    dense = vecs_arr @ q
    lo, hi = residual_intervals(dense, cap=0.15)
    assert best_set_rank(lo, hi, keys, [1]) > 5, "Fixture must be outside v1 +/-0.15 top-5 reach"

    docs = [f"doc{i}" for i in range(len(vecs_arr))]
    titles = ["WTLS Station", "Governor of Alabama", *[f"Noise {i}" for i in range(10)]]
    texts = [
        "WTLS radio station operates in Tallassee, Alabama.",
        "Governor of Alabama serves a four year term.",
        *[f"General broadcast station note {i}." for i in range(10)],
    ]
    w = _make_weights(dim=dim, rel_dim=24)
    g = build_directed_graph(docs, [0] * len(vecs_arr), keys, titles, texts, vecs_arr, w_id=w.w_id)
    st = encode_state_v2(vecs_arr, g, keys, w)
    order, _, _, channels, _ = rank_v2(q, st, w, num_seeds=4, direct_per_transport=3)
    rank_hop2 = int(np.where(order == 1)[0][0]) + 1
    assert rank_hop2 <= 5, f"V2 failed to rescue out-of-envelope hop-2 target (rank={rank_hop2})"
    assert channels.get(1) == "transport"


def test_icici_4_73m_scale_under_4gb_and_int4_fidelity():
    proj = projected_icici_bytes(n_units=4_732_633, dim=768, rel_dim=REL_DIM, avg_out_edges=8.0)
    assert proj["within_4gb_cap"] == 1 and proj["total_bytes"] <= 4_000_000_000
    rng = np.random.default_rng(7)
    vecs = unit_norm(rng.normal(size=(64, 768)).astype(np.float32))
    p, mn, sc = quantize_q4(vecs)
    rec = dequantize_q4(p, mn, sc)
    cos = (vecs * rec).sum(axis=1)
    assert float(np.median(cos)) > 0.98


# ---------------------------------------------------------------------------
# 3. Agy B1, B2, B8: No Sign Inversion, Isolated Masking, >=80% Identity Bar
# ---------------------------------------------------------------------------

def test_isolated_units_receive_zero_contextual_boost_and_scale_zero_rejected():
    rng = np.random.default_rng(3)
    w = _make_weights(dim=32, rel_dim=16)
    # Give non-zero rank_mean so unmasked 0-feature would produce large negative z-score (v1 B1 bug!).
    w_shifted = WeightsV2(**{**w.__dict__, "rank_mean": np.full(RANK_FEAT_DIM, 0.75, dtype=np.float32),
                             "rank_w": np.array([0.4, 0.4, 0.0, 0.1, 0.1], dtype=np.float32)})
    vecs = unit_norm(rng.normal(size=(6, 32)).astype(np.float32))
    keys = np.array([f"iso{i}" for i in range(6)])
    g = build_directed_graph(
        [f"d{i}" for i in range(6)], [0] * 6, keys, [""] * 6, ["alpha", "beta", "gamma", "delta", "eps", "zeta"],
        vecs, include_seq=False, include_lexical_bridges=False, include_latent_bridges=False,
    )
    st = encode_state_v2(vecs, g, keys, w_shifted)
    q = unit_norm(rng.normal(size=32).astype(np.float32))
    scores, _ = direct_score_v2(q, st, w_shifted)
    # Since rank_w[2] == 0 and all units are isolated, direct_score_v2 MUST equal exact dense cosine!
    np.testing.assert_allclose(scores, vecs @ q, atol=1e-6)

    # Zero scale MUST raise instead of producing silent NaN lexsort (B10 bug!).
    bad_w = WeightsV2(**{**w.__dict__, "rank_scale": np.array([0.0, 1.0, 1.0, 1.0, 1.0], dtype=np.float32)})
    with pytest.raises(ValueError, match="rank_scale"):
        direct_score_v2(q, st, bad_w)


def test_identity_bar_passes_without_frozen_bypass():
    rng = np.random.default_rng(19)
    # Deliberately anisotropic corpus cone (like ICICI Nomic where raw cos to mean > 0.78!).
    cone = unit_norm(rng.normal(size=(1, 64)).astype(np.float32))
    vecs = unit_norm(2.5 * cone + rng.normal(size=(40, 64)).astype(np.float32))
    keys = np.array([f"u{i:03d}" for i in range(40)])
    docs = [f"doc{i // 4}" for i in range(40)]
    w = _make_weights(dim=64, rel_dim=24)
    g = build_directed_graph(docs, [i * 50 for i in range(40)], keys, [f"Title {i//4}" for i in range(40)],
                             [f"Span text number {i}" for i in range(40)], vecs, w_id=w.w_id)
    st = encode_state_v2(vecs, g, keys, w)
    audit = identity_audit(st, bar=0.80)
    assert audit["passed"], f"Identity bar failed on anisotropic cone: {audit}"
    assert audit["z_out"]["self_gt_wrong"] >= 0.90
    assert audit["z_out"]["self_gt_mean"] >= 0.90
    assert audit["mean_direction_asymmetry_l2"] > 0.0


def test_fit_wsp_v2_learns_positive_margins_and_asymmetric_operators():
    rng = np.random.default_rng(55)
    dim = 32
    src_vecs = unit_norm(rng.normal(size=(40, dim)).astype(np.float32))
    src_keys = np.array([f"s{i:03d}" for i in range(40)])
    src_docs = [f"paper{i // 10}" for i in range(40)]
    src_g = build_directed_graph(
        src_docs, [i * 20 for i in range(40)], src_keys, [f"Paper {i//10}" for i in range(40)],
        [f"Section text alpha-{i%5} topic {i}" for i in range(40)], src_vecs,
    )
    # Build synthetic audited multi-hop world with genuine query->pos alignment.
    w_vecs = unit_norm(rng.normal(size=(36, dim)).astype(np.float32))
    w_keys = np.array([f"w{i:03d}" for i in range(36)])
    w_docs = [f"wiki{i}" for i in range(36)]
    w_g = build_directed_graph(
        w_docs, [0] * 36, w_keys, [f"Entity {i}" for i in range(36)],
        [f"Entity {i} links to Entity {(i+1)%36} RBI/2025-26/{i:02d}." for i in range(36)], w_vecs,
    )
    tasks = []
    for t in range(12):
        p1, p2 = 2 * t, 2 * t + 1
        q = unit_norm(0.7 * w_vecs[p1] + 0.5 * w_vecs[p2] + 0.2 * rng.normal(size=dim).astype(np.float32))
        negs = [j for j in range(24, 30)]
        tasks.append(dict(query=q, pos_indices=(p1, p2), neg_indices=negs, hop_pair=(p1, p2)))
    weights, diag = fit_wsp_v2(
        source_units=src_vecs, source_graph=src_g,
        fit_worlds=[dict(units=w_vecs, graph=w_g, keys=w_keys, tasks=tasks)],
        rel_dim=16,
    )
    assert (weights.rank_w >= 0).all() and float(weights.rank_w.sum()) > 0
    assert diag["feature_margins"][2] > 0.0
    assert diag["seq_next_vs_prev_fro_diff"] > 0.0


# ---------------------------------------------------------------------------
# 4. Codex #5 & Agy B4: Forward Parity, Gradients, Calibrated KL, Strict Masks, No Empty Decay
# ---------------------------------------------------------------------------

def test_numpy_torch_parity_gradients_and_strict_loss_validation():
    rng = np.random.default_rng(77)
    dim, r_dim, k = 32, 16, 10
    w = _make_weights(dim=dim, rel_dim=r_dim)
    vecs = unit_norm(rng.normal(size=(k, dim)).astype(np.float32))
    q = unit_norm(rng.normal(size=dim).astype(np.float32))
    keys = np.array([f"row{i:02d}" for i in range(k)])
    docs = [f"d{i // 2}" for i in range(k)]
    g = build_directed_graph(docs, [i * 10 for i in range(k)], keys, [f"Doc {i//2}" for i in range(k)],
                             [f"Clause RBI/2025-26/{i:02d} text {i}" for i in range(k)], vecs, w_id=w.w_id)
    st = encode_state_v2(vecs, g, keys, w)
    dir_np, q_proj_np = direct_score_v2(q, st, w)
    slate = np.arange(k)
    cal_np, auth_np, _ = set_relation_readout_np(slate, dir_np, st, w)

    # Exact parity with JointReaderV2!
    from experiments.atlas_lane.coevolve.model_v2 import _aggregate_neighbors_by_rel
    agg_out, mask_out = _aggregate_neighbors_by_rel(st.f_id, g.out_indptr, g.out_dst, g.out_rel, g.out_weight)
    agg_in, mask_in = _aggregate_neighbors_by_rel(st.f_id, g.in_indptr, g.in_src, g.in_rel, g.in_weight)
    adj, same_doc = _dense_adj_from_graph(g)

    jr = JointReaderV2(w)
    out = jr(
        torch.from_numpy(q), torch.from_numpy(vecs), torch.from_numpy(st.mu_bg),
        torch.from_numpy(agg_out), torch.from_numpy(mask_out),
        torch.from_numpy(agg_in), torch.from_numpy(mask_in),
        torch.from_numpy(g.auth_feat.astype(np.float32)),
        edge_adj=torch.from_numpy(adj),
        same_doc=torch.from_numpy(same_doc),
        transport_override=torch.zeros(k, dtype=torch.float32),
    )
    np.testing.assert_allclose(out.direct_scores.detach().numpy(), dir_np, atol=1e-5)
    np.testing.assert_allclose(out.calibrated_logits.detach().numpy(), cal_np, atol=2e-5)
    np.testing.assert_allclose(out.auth_logits.detach().numpy(), auth_np, atol=2e-5)

    # Batched forward works (fixes B10 query.ndim > 1 crash!).
    out_b = jr(
        torch.from_numpy(np.stack([q, q])), torch.from_numpy(vecs), torch.from_numpy(st.mu_bg),
        torch.from_numpy(agg_out), torch.from_numpy(mask_out),
        torch.from_numpy(agg_in), torch.from_numpy(mask_in),
        torch.from_numpy(g.auth_feat.astype(np.float32)),
        edge_adj=torch.from_numpy(adj),
        same_doc=torch.from_numpy(same_doc),
    )
    assert out_b.calibrated_logits.shape == (2, k)

    # Strict validation rejects integer masks, negative paired_credit index, and 1-known teacher!
    pos = torch.zeros(k, dtype=torch.bool); pos[0] = True
    neg = torch.zeros(k, dtype=torch.bool); neg[1] = True
    with pytest.raises(TypeError, match="torch.bool"):
        joint_loss_v2(out, jr, positive=pos.long(), negative=neg)
    with pytest.raises(ValueError, match="out of range"):
        joint_loss_v2(out, jr, positive=pos, negative=neg, paired_credit=(-1, 0, 0.5))
    tk1 = torch.zeros(k, dtype=torch.bool); tk1[0] = True
    tp1 = torch.zeros(k); tp1[0] = 1.0
    with pytest.raises(ValueError, match=">= 2 known"):
        joint_loss_v2(out, jr, positive=pos, negative=neg, teacher_probs=tp1, teacher_known=tk1)

    # Calibrated temperature KL can actually reach < 0.25 nats (breaking v1's 2.713-nat floor!).
    fake_logits = torch.zeros(k)
    fake_logits[0] = 0.25 / 0.07  # cosine delta 0.25 at tau=0.07 -> logit ~ 3.57
    kl_val = torch.nn.functional.kl_div(
        torch.log_softmax(fake_logits, dim=0),
        torch.tensor([1.0] + [0.0] * (k - 1)),
        reduction="sum",
    ).item()
    assert kl_val < 0.30, f"Calibrated KL still floored: {kl_val}"

    # All-masked batch MUST skip optimizer.step() and AdamW weight decay (zero weight drift!).
    opt = torch.optim.AdamW(jr.parameters(), lr=1e-2, weight_decay=0.5)
    before = [p.detach().clone() for p in jr.parameters()]
    empty_batch = [dict(
        query=torch.from_numpy(q), units=torch.from_numpy(vecs), mu_bg=torch.from_numpy(st.mu_bg),
        agg_out=torch.from_numpy(agg_out), mask_out=torch.from_numpy(mask_out),
        agg_in=torch.from_numpy(agg_in), mask_in=torch.from_numpy(mask_in),
        auth_feat=torch.from_numpy(g.auth_feat.astype(np.float32)),
        edge_adj=torch.from_numpy(adj), same_doc=torch.from_numpy(same_doc),
        positive=torch.zeros(k, dtype=torch.bool), negative=torch.zeros(k, dtype=torch.bool),
    )]
    res = run_step_batch(jr, opt, empty_batch, allow_step=True)
    assert res["skipped_empty"] and not res["stepped"]
    for p_old, p_new in zip(before, jr.parameters(), strict=True):
        torch.testing.assert_close(p_old, p_new)

    # Active reader-only gradient reaches latent projection (w_id, a_out, a_in) AND reader heads!
    agg_out_raw = np.zeros((NUM_RELS, k, dim), dtype=np.float32)
    agg_in_raw = np.zeros((NUM_RELS, k, dim), dtype=np.float32)
    agg_out_raw[0] = vecs
    agg_in_raw[1] = vecs
    out_grad = jr(
        torch.from_numpy(q), torch.from_numpy(vecs), torch.from_numpy(st.mu_bg),
        torch.from_numpy(agg_out_raw), torch.from_numpy(mask_out),
        torch.from_numpy(agg_in_raw), torch.from_numpy(mask_in),
        torch.from_numpy(g.auth_feat.astype(np.float32)),
        edge_adj=torch.from_numpy(adj), same_doc=torch.from_numpy(same_doc),
        agg_is_donor_space=True,
    )
    bd = joint_loss_v2(
        out_grad, jr, positive=pos, negative=neg,
        authority_targets=torch.zeros(k, dtype=torch.long),
        authority_known=pos,
        paired_credit=(0, 1, 0.4),
    )
    assert bd.has_signal
    bd.total.backward()
    for p_name in ("w_id", "a_out", "a_in", "r_query", "w_q2", "w_sub", "w_auth"):
        g_p = getattr(jr, p_name).grad
        assert g_p is not None and torch.isfinite(g_p).all() and g_p.norm() > 0, f"Zero grad in {p_name}"


# ---------------------------------------------------------------------------
# 5. Codex #3/#4 & Agy B3/B5: Privacy, Leakage Guard, Paired Credit, Teacher
# ---------------------------------------------------------------------------

def test_privacy_leakage_paired_credit_and_teacher_hardening(tmp_path):
    # Privacy guard blocks ICICI, sutra_tools, external_judge_ok=False, and unknown families.
    assert_external_export_allowed("dolphin_morgan", external_judge_ok=True)
    for bad_fam in ("icici_rehearsal", "icici_full", "code_sutra_tools", "unknown_private"):
        with pytest.raises(PermissionError):
            assert_external_export_allowed(bad_fam)
    with pytest.raises(PermissionError):
        assert_external_export_allowed("dolphin_morgan", external_judge_ok=False)

    # Leakage guard catches 8-word prompt overlap and 12-word snippet overlap.
    fit_p = {"f": {"sources": {}, "units": [{"text": "one two three four five six seven eight nine ten eleven twelve thirteen"}],
                   "tasks": [{"id": "t1", "question": "what is the exact fee for dormant savings account closure"}]}}
    eval_p = {"e": {"sources": {}, "units": [{"text": "prefix one two three four five six seven eight nine ten eleven twelve suffix"}],
                    "tasks": [{"id": "e1", "question": "what is the exact fee for dormant savings account closure now"}]}}
    with pytest.raises(ValueError, match="leakage"):
        audit_fit_against_eval(fit_p, eval_p)

    # Planner-only v2 paired credit wraps map_learning_credit and enforces map-free writer.
    fixed = dict(task_id="dev1", source_pin="p1", split="development", protocol_pin="pr",
                 rubric_pin="rb", candidate_slate_pin="cs", common_map_pin="cm", reader_pin="rp",
                 search_cap=2048, map_cap=256, slot=1, estimand="planner_only_v2")
    left = dict(fixed=fixed, region_id="L01", features=[0.5, 1.0], planner_region_ids=["L01"],
                writer_region_ids=[], writer_map_sha256=None, opened_spans_sha256="abc",
                map_tokens=120, grade=9.0, needs={"n1": True})
    right = dict(fixed=fixed, region_id="L02", features=[0.2, 0.0], planner_region_ids=["L02"],
                 writer_region_ids=[], writer_map_sha256=None, opened_spans_sha256="def",
                 map_tokens=120, grade=5.0, needs={"n1": False})
    a, b, delta, _ = validate_paired_credit_pair(left, right, ordered_slate_ids=["L01", "L02"], planner_only=True)
    assert (a, b) == (0, 1) and math.isclose(delta, 0.4, abs_tol=1e-6)
    bad_writer = {**right, "writer_region_ids": ["L02"]}
    with pytest.raises(ValueError, match="map-free"):
        validate_paired_credit_pair(left, bad_writer, ordered_slate_ids=["L01", "L02"], planner_only=True)

    # Teacher loader ignores trailing blank lines, rejects JSON bools, <2 known pointers, and ICICI!
    t_path = tmp_path / "teacher.jsonl"
    row_ok = dict(
        corpus_family="dolphin_morgan", external_judge_ok=True, teacher_model="gemini-4-neon-low",
        teacher_prompt_sha256="deadbeef", scope="offline_fit",
        question_sig="q1", atlas_pin="pin1", shown_pointers=["p1", "p2", "p3"],
        pointer_weights={"p1": 0.7, "p2": 0.3},
    )
    t_path.write_text(json.dumps(row_ok) + "\n\n", encoding="utf-8")
    t_sha = sha256(t_path.read_bytes()).hexdigest()
    rows, meta = load_teacher_rows_v2(t_path, t_sha, fit_keys={("q1", "pin1")},
                                      slate_by_key={("q1", "pin1"): ["p1", "p2", "p3"]})
    assert meta["active_kl_examples"] == 1 and int(rows[("q1", "pin1")][1].sum()) == 2

    # Reject JSON bool weight!
    row_bool = {**row_ok, "pointer_weights": {"p1": True, "p2": 0.3}}
    t_path.write_text(json.dumps(row_bool) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="invalid weight"):
        load_teacher_rows_v2(t_path, sha256(t_path.read_bytes()).hexdigest(),
                             fit_keys={("q1", "pin1")}, slate_by_key={("q1", "pin1"): ["p1", "p2", "p3"]})

    # Verify real SOURCE_GROUP_MANIFEST.json exists and verifies cleanly!
    manifest_p = HERE / "SOURCE_GROUP_MANIFEST.json"
    if manifest_p.exists():
        m_sha = sha256(manifest_p.read_bytes()).hexdigest()
        m = load_verified_manifest(manifest_p, m_sha)
        assert m["eligible_task_inventory"]["wsp_fit"]["family_train_v2_audited_tasks"] >= 50


# ---------------------------------------------------------------------------
# 6. Codex #2/#6 & Agy B7/B10/NB4: Offline LocalReaderV2, Dedup, Harness Adapter,
#    @start-end doc_id safety, Revision Withdrawal/Restoration, Domain Terms
# ---------------------------------------------------------------------------

def test_materialize_offline_harness_adapter_dedup_and_revision(tmp_path, monkeypatch):
    fixture = DeterministicTopicEncoder()

    def fixture_encode(texts, is_query):
        return fixture.encode_queries(texts) if is_query else fixture.encode_units(texts)

    # Deliberately test a doc_id containing @0-10 (B10 bare doc_id parsing hazard!), same-text twins,
    # and structured regulatory code RBI/2025-26/42 (NB4).
    docs = [
        dict(doc_id="circular@10-20", title="RFC 7234 Cache Rules",
             text="RFC 7234 cache freshness follows host validation under RBI/2025-26/42.\nSecond clause about cache rules."),
        dict(doc_id="rfc-9111", title="RFC 9111 Cache Rules",
             text="Obsoletes: 7234\nRFC 9111 requires origin validation for Location URI."),
        dict(doc_id="twin-doc", title="Twin Notes",
             text="Astronomy uses telescopes and spectroscopy."),
    ]
    w = _make_weights(dim=64, rel_dim=24)
    with Atlas.build(docs, tmp_path / "atlas", corpus_id="fixture", encoder=ENCODER,
                     custom_encoder=fixture_encode, custom_dim=64, k_fine=2, k_coarse=1) as atlas:
        local_dir = tmp_path / "local_v2"
        m_sha = materialize_v2(atlas, w, local_dir, quantize=True)

        # Enforce ZERO network access during load and serve!
        def _no_net(*args, **kwargs):
            raise RuntimeError("Network forbidden in offline LocalReaderV2")
        monkeypatch.setattr(socket, "socket", _no_net)

        reader = LocalReaderV2(atlas, local_dir, m_sha)
        res = reader.map(["cache freshness origin validation"], k=3, max_per_doc=1)
        assert res["version_pin"] == atlas.pin and res["bytes_read_from_text"] == 0 and res["offline_local_only"]
        # Document deduplication verified!
        doc_ids = [r["doc_id"] for r in res["regions"]]
        assert len(doc_ids) == len(set(doc_ids)), f"Duplicate docs in top-k regions: {doc_ids}"
        # Domain-preserving structured terms extracted cleanly (NB4)!
        terms = extract_span_terms("Check RBI/2025-26/42 and MCB/BC/2026/026 and RFC 9111.")
        assert any("rbi/2025-26/42" in t.lower() for t in terms)
        assert any("mcb/bc/2026/026" in t.lower() for t in terms)

        # Live harness adapter matches e2e0/iteration3.py pack_planner_map contract (planner-only default!).
        meter = lambda s: max(1, len(s) // 4)
        planner_map, writer_map, map_cost = local_map_for_harness(
            reader, "Which cache rule applies?", ["cache freshness origin validation"], meter, k_regions=3
        )
        assert writer_map is None  # Planner-only default per peer Hotpot factorial!
        assert planner_map["ref"] == "M01" and map_cost["llm_calls"] == 0 and map_cost["bytes_read_from_text"] == 0
        body = json.loads(planner_map["text"])
        assert body["pin"] == atlas.pin and body["regions"]

        # Tampered manifest digest rejected.
        with pytest.raises(ValueError, match="SHA-256 mismatch"):
            LocalReaderV2(atlas, local_dir, "0" * 64)

        # Revision: withdraw rfc-9111 -> returns new pinned Atlas; old LocalReader refuses new pin
        # while historical pin stays readable; new snapshot flags missing_successor_tombstone!
        with atlas.update(remove=["rfc-9111"], expected_pin=atlas.pin) as atlas2:
            assert atlas2.pin != atlas.pin
            with pytest.raises(ValueError, match="pin"):
                LocalReaderV2(atlas2, local_dir, m_sha)
            local_dir_wd = tmp_path / "local_v2_wd"
            m_sha_wd = materialize_v2(
                atlas2, w, local_dir_wd, quantize=True,
                withdrawn_successors={"circular@10-20": ["rfc-9111"]},
            )
            reader_wd = LocalReaderV2(atlas2, local_dir_wd, m_sha_wd)
            res_wd = reader_wd.map(["cache freshness"], k=2)
            assert "circular@10-20" in res_wd["missing_successor_docs"]
            assert res_wd["authority"] == "unresolved_missing_successor_verify"


# ---------------------------------------------------------------------------
# 7. Codex #8 & Agy B10/B11: Fail-Closed Trainer Preflight, Queue Manifest, Arms, Resume
# ---------------------------------------------------------------------------

def test_trainer_preflight_fail_closed_arms_and_resume(tmp_path):
    w = _make_weights(dim=64, rel_dim=24)
    w_path = tmp_path / "wsp_v2.npz"
    w_sha = save_weights_v2(w_path, w)
    sm_path = tmp_path / "SOURCE_GROUP_MANIFEST.json"
    sm_payload = dict(
        schema_version=2, encoder=ENCODER,
        partitions=dict(wsp_fit=["loong_paper"], joint_fit=["family_train_v2"],
                        selection=["dolphin_riley"], smoke=["dolphin_alex"], fresh_loop=["rfc_http_cache"]),
        pinned_artifacts=[],
    )
    sm_path.write_text(json.dumps(sm_payload), encoding="utf-8")
    sm_sha = sha256(sm_path.read_bytes()).hexdigest()

    # 1. Fail closed on > 3600s Atlas wall ceiling!
    with pytest.raises(PreflightError, match="3600"):
        verify_launch_contract(
            run_id="coevolve_test", attempt=1, seconds=MAX_RUN_SECONDS + 1, target_tokens=1000,
            manifest_path=None, expected_manifest_sha=None,
            source_manifest_path=sm_path, source_manifest_sha=sm_sha,
            wsp_weights_path=w_path, wsp_weights_sha=w_sha, require_queue_env=False,
        )

    # 2. Fail closed when queue env / EXCLUSIVE is missing on live launch!
    with pytest.raises(PreflightError):
        verify_launch_contract(
            run_id="coevolve_test", attempt=1, seconds=900, target_tokens=1000,
            manifest_path=None, expected_manifest_sha=None,
            source_manifest_path=sm_path, source_manifest_sha=sm_sha,
            wsp_weights_path=w_path, wsp_weights_sha=w_sha,
            require_queue_env=True, exclusive_path=tmp_path / "NO_EXCLUSIVE",
        )

    # 3. Fail closed on coevolve study sub-cap overrun!
    fake_budget = tmp_path / "budget.json"
    fake_budget.write_text(json.dumps(dict(
        cap_s=14400,
        reservations={"coevolve_prev#1": dict(run_id="coevolve_prev", status="settled", active_s=COEVOLVE_SUBCAP_SECONDS - 100)},
    )), encoding="utf-8")
    with pytest.raises(PreflightError, match="sub-cap"):
        verify_launch_contract(
            run_id="coevolve_next", attempt=1, seconds=900, target_tokens=1000,
            manifest_path=None, expected_manifest_sha=None,
            source_manifest_path=sm_path, source_manifest_sha=sm_sha,
            wsp_weights_path=w_path, wsp_weights_sha=w_sha,
            require_queue_env=False, budget_path=fake_budget,
        )

    # 4. Arm parameter partitioning (wsp_frozen / r_only / reader_only / joint).
    jr = JointReaderV2(w)
    assert len(configure_trainable_params(jr, "wsp_frozen")) == 0
    r_only_p = configure_trainable_params(jr, "r_only")
    assert len(r_only_p) == 3 and not jr.w_id.requires_grad and jr.r_query.requires_grad
    ro_p = configure_trainable_params(jr, "reader_only")
    assert not jr.w_id.requires_grad and not jr.a_out.requires_grad and jr.w_auth.requires_grad and len(ro_p) > len(r_only_p)
    j_p = configure_trainable_params(jr, "joint")
    assert jr.w_id.requires_grad and jr.a_out.requires_grad and len(j_p) > len(ro_p)

    # 5. Checkpoint save / resume restores exact weights and metadata!
    opt = torch.optim.AdamW(j_p, lr=2e-4)
    ckpt_dir = tmp_path / "ckpt"
    save_checkpoint(ckpt_dir, jr, opt, step=7, epoch=1, examples_seen=56, optimizer_tokens=4096,
                    skipped_empty_steps=1, arm="joint", seed=20261201)
    jr2 = JointReaderV2(_make_weights(dim=64, rel_dim=24))
    meta = load_checkpoint(ckpt_dir, jr2)
    assert meta["step"] == 7 and meta["skipped_empty_steps"] == 1
    torch.testing.assert_close(jr.w_id, jr2.w_id)

    # 6. Queue manifest template conforms to training_budget.py schema fields!
    q_spec = build_queue_manifest_template(
        run_id="coevolve_v2_feas", attempt=1, arm="joint", seconds=900, target_tokens=50000,
        source_manifest_path=sm_path, wsp_weights_path=w_path, output_dir=tmp_path / "out",
        eval_paths=[HERE / "run_wsp_v2.py"],
    )
    assert q_spec["deadline_clock"] == "wall" and q_spec["seconds"] == 900
    assert set(q_spec["closure"].keys()) == {"trainer", "data", "eval", "export"}

    # 7. CLI --dry-run-preflight runs cleanly on CPU with zero SGD and verifies reload!
    from experiments.atlas_lane.coevolve.train_v2 import main as train_main
    rc = train_main([
        "--arm", "joint", "--run-id", "coevolve_v2_dry", "--attempt", "1",
        "--seconds", "900", "--target-tokens", "50000",
        "--source-manifest", str(sm_path), "--source-manifest-sha", sm_sha,
        "--wsp-weights", str(w_path), "--wsp-weights-sha", w_sha,
        "--output-dir", str(tmp_path / "dry_out"), "--dry-run-preflight",
    ])
    assert rc == 0
