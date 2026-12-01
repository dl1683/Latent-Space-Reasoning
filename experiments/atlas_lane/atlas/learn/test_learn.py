"""Comprehensive unit & boundary test suite for `A/atlas/learn/` (CPU-only, 0.0 GPU-h)."""
from __future__ import annotations

import json
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "4"

from experiments.atlas_lane.atlas.core import Atlas
from experiments.atlas_lane.atlas.interpret.records import extract_bundle_from_multi
from experiments.atlas_lane.atlas.learn.apply import MapImprover
from experiments.atlas_lane.atlas.learn.dataset import (
    _discover_iter2_run_episodes,
    allowed_path,
    atomic_write_json,
    file_sha256,
    question_signature,
    verify_split_leakage,
)
from experiments.atlas_lane.atlas.learn.features import _extract_envelope_terms_from_record
from experiments.atlas_lane.atlas.learn.train_common import (
    TRAIN_PLAN_PATH,
    BudgetExceededError,
    LeakageError,
    PriorScreen,
    StudyBudgetLedger,
    UnapprovedTrainingError,
    atomic_save_torch_checkpoint,
    require_gpu_approval,
    thermal_pace,
    verified_load_torch_checkpoint,
    verify_wsp_parity,
)
from experiments.atlas_lane.atlas.learn.train_distill_selector import (
    run_cpu_synthetic_smoke as run_arm2a_smoke,
)
from experiments.atlas_lane.atlas.learn.train_encoder_adapter import (
    mine_corpus_internal_pairs,
    run_cpu_synthetic_smoke as run_arm2bc_smoke,
)
from experiments.atlas_lane.atlas.learn.wsp import (
    compute_ranking_metrics,
    derangement_indices,
    fit_reg_procrustes_matrix,
    fit_residual_ridge_matrix,
    select_diverse_terms,
)


def test_question_signature_merges_punctuation_twins():
    q_stage0 = "A minor's account — the minor just turned 18. What needs to happen?"
    q_icici = "A minor's account: the minor just turned 18. What needs to happen?"
    assert question_signature(q_stage0) == question_signature(q_icici)


def test_forbidden_paths_blocked():
    assert not allowed_path(Path("C:/data/confirm/tasks.json"))
    assert not allowed_path(Path("C:/data/holdout_v1/x.json"))
    assert not allowed_path(Path("C:/data/sealed/eval.json"))
    assert allowed_path(Path("C:/data/e2e0/stage0/graded.json"))


def test_iter2_both_top_level_and_grade_panel_layouts(tmp_path: Path):
    # Layout A: real harness `grade-<panel>/graded.json`
    run_dir = tmp_path / "atlas-iter2-real-layout"
    panel_dir = run_dir / "stage0"
    grade_dir = run_dir / "grade-stage0"
    panel_dir.mkdir(parents=True)
    grade_dir.mkdir(parents=True)
    atomic_write_json(
        grade_dir / "graded.json",
        {
            "grades": [
                {"id": "iter1:stage0:ignored", "score": 9.0, "grounded": 9, "citations_check_out": True},
                {"id": "iter2:stage0:ep1", "score": 9.0, "grounded": 9, "expert_quality": 9, "citations_check_out": True},
                {"id": "iter2:stage0:ep2", "score": 9.0, "grounded": 9, "expert_quality": 9, "citations_check_out": False},
            ]
        },
    )
    atomic_write_json(
        panel_dir / "result.json",
        {
            "results": [
                {
                    "key": "ep1",
                    "world": "rfc_http_cache",
                    "task": "G1",
                    "arm": "atlas_then_search",
                    "question": "What does RFC 9111 section 4.4 say after a POST?",
                    "initial": ["RFC 9111 POST cache invalidation"],
                    "followup": ["RFC 9111 section 4.4"],
                    "citations": [
                        {"ref": "M01", "doc_id": "map", "text": "map citation ignored"},
                        {"ref": "E01", "doc_id": "new-rule", "text": "POST invalidates stored responses"},
                    ],
                    "opened": [{"ref": "E01", "doc_id": "new-rule"}],
                    "map": {"text": json.dumps({"regions": [{"region_id": "R002", "representatives": []}]})},
                    "tool_trace": [{"tool": "open", "delivered": [{"ref": "E01", "row": 7}]}],
                    "answer": "Cache must invalidate [E01].",
                },
                {
                    "key": "ep2",
                    "world": "rfc_http_cache",
                    "task": "G2",
                    "arm": "search",
                    "question": "Another question",
                    "initial": ["q"],
                    "followup": [],
                    "citations": [{"ref": "E01", "doc_id": "bad", "text": "bad"}],
                    "opened": [],
                    "tool_trace": [],
                    "answer": "Bad cite [E01].",
                },
            ]
        },
    )
    eps, pinned = _discover_iter2_run_episodes(run_dir)
    assert len(eps) == 2
    assert len(pinned) == 2
    by_k = {e["episode_key"]: e for e in eps}
    assert by_k["ep1"]["grade"]["high_grade"] is True
    assert by_k["ep1"]["citations"][0]["ref"] == "E01"
    assert by_k["ep1"]["shown_region_ids_explicit"] == [2]
    # Failed citation verification must disqualify high_grade!
    assert by_k["ep2"]["grade"]["high_grade"] is False


def test_verify_split_leakage_and_ranking_metrics_integrity():
    clean = [
        {"has_supervision": True, "question_sig": "a", "pos_doc_ids": ["d1"], "task_fold": 0, "doc_cluster_fold": 0, "corpus_family": "icici", "loco_fold": "icici"},
        {"has_supervision": True, "question_sig": "b", "pos_doc_ids": ["d2"], "task_fold": 1, "doc_cluster_fold": 1, "corpus_family": "rfc", "loco_fold": "rfc"},
    ]
    assert verify_split_leakage(clean)["all_clean"] is True

    leaky = [
        {"has_supervision": True, "question_sig": "a", "pos_doc_ids": ["d1"], "task_fold": 0, "doc_cluster_fold": 0, "corpus_family": "icici", "loco_fold": "icici"},
        {"has_supervision": True, "question_sig": "a", "pos_doc_ids": ["d1"], "task_fold": 1, "doc_cluster_fold": 1, "corpus_family": "icici", "loco_fold": "wrong"},
    ]
    audit = verify_split_leakage(leaky)
    assert audit["all_clean"] is False
    assert audit["task_fold_qsig_leaks"] == 1
    assert audit["doc_cluster_doc_leaks"] == 1
    assert audit["loco_fold_leaks"] == 1

    # Duplicate ranked IDs must NOT double-count recall or push NDCG > 1.0!
    m = compute_ranking_metrics([1, 1, 1, 2], {1: 0.5, 3: 1.5}, ks=(3,), total_positives_override=3)
    assert m["recall@3"] <= 1.0 / 3.0 + 1e-9
    assert 0.0 <= m["ndcg@3"] <= 1.0


def test_wsp_procrustes_exact_orthogonality_and_woodbury_parity():
    rng = np.random.default_rng(2026)
    n, d = 12, 96
    Q = rng.standard_normal((n, d))
    Q /= np.linalg.norm(Q, axis=1, keepdims=True)
    Y = rng.standard_normal((n, d))
    Y /= np.linalg.norm(Y, axis=1, keepdims=True)

    R_fast = fit_reg_procrustes_matrix(Q, Y, alpha=4.5).astype(np.float64)
    U, _s, Vt = np.linalg.svd(Q.T @ Y + 4.5 * np.eye(d), full_matrices=False)
    R_full = U @ Vt
    assert float(np.max(np.abs(R_fast - R_full))) < 1e-5
    assert float(np.max(np.abs(R_fast.T @ R_fast - np.eye(d)))) < 1e-5

    W_dual = fit_residual_ridge_matrix(Q, Y, lam=7.5).astype(np.float64)
    W_primal = np.eye(d) + np.linalg.solve(Q.T @ Q + 7.5 * np.eye(d), Q.T @ (Y - Q))
    assert float(np.max(np.abs(W_dual - W_primal))) < 1e-5


def test_derangement_and_mmr_cosine_and_token_dedup():
    for n in (2, 5, 29):
        perm = derangement_indices(n, seed=42)
        assert sorted(perm.tolist()) == list(range(n))
        assert not bool((perm == np.arange(n)).any())

    # Non-unit prototypes must still be normalized inside MMR cosine!
    terms = ["RFC 9111 section 4.4", "RFC 9111", "section 4.4", "Cache-Control", "POST invalidation"]
    scores = np.array([2.5, 2.4, 2.3, 1.8, 1.5])
    protos = np.eye(len(terms), dtype=np.float32) * 5.0
    sel = [terms[i] for i in select_diverse_terms(terms, scores, protos, max_terms=3, mmr_lambda=0.75)]
    assert sel[0] == "RFC 9111 section 4.4"
    assert "Cache-Control" in sel and "POST invalidation" in sel
    assert "RFC 9111" not in sel and "section 4.4" not in sel


def test_envelope_terms_drop_unigram_fragments():
    terms = _extract_envelope_terms_from_record(title="Miss Sara Sampson", doc_id="wiki-123", doc_type="reference passage")
    term_strs = {t for t, _k in terms}
    assert "Miss Sara Sampson" in term_strs
    assert "Sara" not in term_strs and "Miss" not in term_strs


def test_bidirectional_supersession_chain_closure_on_synthetic_atlas():
    """Verify A -> H (predecessor of held-out H), H -> B (successor), and inactive bridge A -> X(inactive) -> H are ALL excluded!"""
    dim = 8
    rng = np.random.default_rng(11)
    # Docs: 0=A (predecessor), 1=X (inactive bridge), 2=H (held-out!), 3=B (successor), 4=SAFE (isolated active)
    envelopes = [
        SimpleNamespace(doc_idx=0, doc_id="doc_A", title="Old Rule A", superseded_by=["doc_X"]),
        SimpleNamespace(doc_idx=1, doc_id="doc_X", title="Inactive Bridge X", superseded_by=["doc_H"]),
        SimpleNamespace(doc_idx=2, doc_id="doc_H", title="Held Out Rule H", superseded_by=["doc_B"]),
        SimpleNamespace(doc_idx=3, doc_id="doc_B", title="Successor Rule B", superseded_by=[]),
        SimpleNamespace(doc_idx=4, doc_id="doc_SAFE", title="Unrelated Safe Doc", superseded_by=[]),
    ]
    doc_vecs = rng.standard_normal((5, dim)).astype(np.float32)
    doc_active = np.array([True, False, True, True, True], dtype=bool)
    unit_doc_idx = np.array([0, 0, 1, 1, 2, 2, 3, 3, 4, 4], dtype=np.int32)
    unit_vecs = rng.standard_normal((10, dim)).astype(np.float32)

    class _MockBank:
        def take_rows(self, idx):
            return unit_vecs[idx]

    mock_atlas = SimpleNamespace(
        corpus_id="synth",
        dim=dim,
        envelopes=envelopes,
        hierarchy=SimpleNamespace(doc_active=doc_active, doc_vecs=doc_vecs),
        unit_doc_idx=unit_doc_idx,
        bank_isolated=_MockBank(),
        bank_late=None,
    )
    screen = PriorScreen(forbidden_doc_ids={"doc_H"})
    mined = mine_corpus_internal_pairs(mock_atlas, screen, max_same_doc_pairs=50, max_supersession_pairs=50)
    assert len(mined["source_doc_ids"]) > 0
    for d1, d2 in mined["source_doc_ids"]:
        assert d1 == "doc_SAFE" and d2 == "doc_SAFE", f"Leaked chain member: {(d1, d2)}"


def test_arm2_ledger_reservations_aborts_approval_thermal_and_checkpoints(tmp_path: Path, monkeypatch):
    # 1. PriorScreen refuses empty pos_doc_ids when supervised held-out tasks are passed!
    with pytest.raises(LeakageError):
        PriorScreen.from_heldout_tasks([{"question": "Q?", "has_supervision": True, "pos_doc_ids": []}])

    # 2. StudyBudgetLedger concurrent reservations + non-overwriting aborted attempts!
    ledger = StudyBudgetLedger(ledger_path=tmp_path / "ledger.json", max_run_gpu_seconds=3600.0, max_total_gpu_seconds=5000.0)
    with pytest.raises(BudgetExceededError):
        ledger.reserve_run("too_big", 3601.0)
    a1 = ledger.reserve_run("run1", 3000.0)
    # Concurrent second reservation for 2500s would exceed 5000s total -> MUST fail!
    with pytest.raises(BudgetExceededError):
        ledger.reserve_run("run2", 2500.0)
    # Simulate aborted attempt recording 600s spent -> releases reservation & logs immutable attempt!
    st1 = ledger.finalize_attempt(a1, run_id="run1", arm="arm2b", active_gpu_seconds=600.0, wall_seconds=610.0, training_tokens=0, status="aborted")
    assert st1["total_gpu_seconds"] == 600.0
    # Reusing same run_id creates a NEW attempt_id and accumulates (never overwrites!)
    a2 = ledger.reserve_run("run1", 1000.0)
    assert a2 != a1
    st2 = ledger.finalize_attempt(a2, run_id="run1", arm="arm2b", active_gpu_seconds=400.0, wall_seconds=410.0, training_tokens=0, status="completed")
    assert st2["total_gpu_seconds"] == 1000.0
    assert len(st2["attempts"]) == 2

    # 3. Approval gate refuses flag alone (needs signed receipt + queue env!)
    with pytest.raises(UnapprovedTrainingError):
        require_gpu_approval(device="cuda", confirm_approved=True)
    receipt = tmp_path / "approval.json"
    atomic_write_json(receipt, {"approved_by": "antigravity_dictator", "plan_sha256": file_sha256(TRAIN_PLAN_PATH), "run_id": "r1"})
    monkeypatch.delenv("ASTRA_GPU_QUEUE_ACTIVE", raising=False)
    monkeypatch.delenv("GPU_QUEUE_JOB_ID", raising=False)
    with pytest.raises(UnapprovedTrainingError, match="gpu_queue"):
        require_gpu_approval(device="cuda", confirm_approved=True, approval_receipt_path=receipt, run_id="r1")

    # 4. Fail-closed thermal telemetry check!
    with pytest.raises(RuntimeError, match="telemetry unavailable"):
        thermal_pace(device="cuda:0", fail_closed=True, temp_fn=lambda: None)
    assert thermal_pace(device="cuda:0", fail_closed=True, temp_fn=lambda: 72.0) == 72.0

    # 5. Atomic SHA-256 checkpoint verification + empty-hash refusal + tamper detection + NaN parity check
    import torch

    ckpt = tmp_path / "model.pt"
    digest = atomic_save_torch_checkpoint(ckpt, {"w": torch.ones(4)}, metadata={"arm": "test"})
    with pytest.raises(ValueError, match="expected_sha256"):
        verified_load_torch_checkpoint(ckpt, expected_sha256="")
    loaded = verified_load_torch_checkpoint(ckpt, expected_sha256=digest)
    assert float(loaded["w"].sum()) == 4.0
    raw = ckpt.read_bytes()
    ckpt.write_bytes(raw[:-1] + bytes([raw[-1] ^ 0xFF]))
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        verified_load_torch_checkpoint(ckpt, expected_sha256=digest)

    # NaN parity must FAIL!
    with pytest.raises(AssertionError):
        verify_wsp_parity(lambda x: x * float("nan"), np.eye(8, dtype=np.float32), atol=1e-5)


def test_arm2_cpu_synthetic_smokes_and_wsp_parity():
    res_a = run_arm2a_smoke()
    assert res_a["ok"] is True and res_a["gpu_hours"] == 0.0
    res_bc = run_arm2bc_smoke()
    assert res_bc["ok"] is True and res_bc["gpu_hours"] == 0.0
    assert res_bc["step0_identity_diff"] < 1e-6
    assert res_bc["step0_wsp_diff"] < 1e-5


def test_map_improver_security_identity_bypass_and_live_rfc_atlas(tmp_path: Path):
    w_path = tmp_path / "weights.npz"
    np.savez_compressed(w_path, arm1a_bge_isolated_W=np.eye(384, dtype=np.float32))
    cfg_missing_sha = tmp_path / "cfg_no_sha.json"
    atomic_write_json(cfg_missing_sha, {"weights_path": str(w_path), "weights_sha256": ""})
    with pytest.raises(ValueError, match="weights_sha256"):
        MapImprover.from_config(cfg_missing_sha)

    cfg_bad_sha = tmp_path / "cfg_bad_sha.json"
    atomic_write_json(cfg_bad_sha, {"weights_path": str(w_path), "weights_sha256": "0" * 64})
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        MapImprover.from_config(cfg_bad_sha)

    # Live integration smoke on tiny persisted `rfc_g0` Atlas (both true identity bypass AND promoted config!)
    rfc_dir = Path("C:/Users/devan/lsr_atlas_data/atlas_interpret_v1/atlases/rfc_g0")
    if rfc_dir.is_dir():
        atlas = Atlas.load(rfc_dir, device="cpu")
        try:
            multi = atlas.map_many(
                ["RFC 7234 POST cache invalidation", "HTTP cache invalidation after POST 200"],
                k_regions=6,
                summarizer="none",
            )
            # 1. Identity must be a TRUE no-op bypass on bundle terms!
            id_imp = MapImprover.identity()
            b0 = extract_bundle_from_multi(multi, task="How must a cache treat POST 200?", atlas=atlas)
            b_id = id_imp.improve_bundle(atlas, b0, multi=multi)
            assert b_id.corpus_terms == b0.corpus_terms

            # 2. Live learned MapImprover (if map_config.json present)
            live_cfg = Path(__file__).resolve().parent / "map_config.json"
            if live_cfg.is_file():
                imp = MapImprover.from_config(live_cfg)
                m1 = imp.improve_multi(atlas, multi, task="How must a cache treat POST 200?", k_regions=4, max_terms=6)
                assert int(m1.map_cost["bytes_read_from_text"]) == 0
                assert m1.stats["k_regions"] == len(m1.consensus_regions)
                b1_in = extract_bundle_from_multi(m1, task="How must a cache treat POST 200?", atlas=atlas)
                b1 = imp.improve_bundle(atlas, b1_in, multi=m1, max_terms=6)
                assert b1.bytes_read_from_text == 0
                assert b1.valid_pointers == b1_in.valid_pointers
        finally:
            atlas.close()
