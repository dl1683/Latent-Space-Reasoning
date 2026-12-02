from __future__ import annotations

import hashlib
import copy
import numpy as np
import torch

from experiments.joint_corpus_v1.musique_transfer_eval import (
    audit_fit_overlap,
    TransferInputs,
    _cluster_bootstrap_delta,
    _normalized,
    _per_task_arrays,
    _rank_candidates,
    _shingles,
    attach_support_overlap,
    validate_embedding_manifest_against_fit,
)
from experiments.joint_corpus_v1.joint_corpus import CorpusChunk
from experiments.joint_corpus_v1.train_eval import CorpusDataset


def test_rank_candidates_uses_local_pool_order_for_exact_ties():
    queries = torch.tensor([[1.0, 0.0]])
    docs = torch.tensor([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
    candidate_positions = np.asarray([[2, 0, 1]], dtype=np.int32)

    order = _rank_candidates(
        queries, docs, candidate_positions, device=torch.device("cpu")
    )

    assert order.tolist() == [[1, 2, 0]]


def test_per_task_metrics_count_all_supports_and_keep_dense_overlap_paired():
    rankings = np.asarray([[0, 1, 2], [1, 0, 2]], dtype=np.int32)
    dense = np.asarray([[0, 1, 2], [0, 1, 2]], dtype=np.int32)
    support = np.asarray([[True, True, False], [False, True, True]])
    valid = np.ones((2, 3), dtype=np.bool_)

    metrics = _per_task_arrays(rankings, support, valid, dense)

    assert metrics[1]["support_recall"].tolist() == [0.5, 0.5]
    assert metrics[2]["support_recall"].tolist() == [1.0, 0.5]
    assert metrics[2]["complete_support"].tolist() == [True, False]
    assert metrics[2]["dense_topk_retained"].tolist() == [2, 2]


def test_normalization_and_shingles_are_stable_for_unicode_case_and_space():
    assert _normalized("  Café\u00a0ROUGE  ") == "café rouge"
    assert _shingles("A b c d e f") == _shingles("a   b c d e f")
    assert _shingles("a b c d") == frozenset()


def test_support_overlap_is_attached_only_to_support_paragraphs():
    source_row = {
        "id": "2hop__a_b",
        "question": "Which shared page?",
        "paragraphs": [
            {"idx": 0, "title": "Support Page", "paragraph_text": "support"},
            {"idx": 1, "title": "Distractor Page", "paragraph_text": "distractor"},
        ],
    }
    inputs = TransferInputs(
        source_rows=[source_row],
        gold_supports={"2hop__a_b": {0}},
        dataset=None,  # This helper must not inspect or encode the dataset.
        document_keys=("support-key", "distractor-key"),
        document_titles=("Support Page", "Distractor Page"),
        document_texts=("Support Page\nsupport", "Distractor Page\ndistractor"),
        task_document_positions=np.asarray([[0, 1]], dtype=np.int32),
        task_valid_positions=np.asarray([[True, True]]),
        task_ids=("2hop__a_b",),
        task_hops=(2,),
    )
    overlap = {
        "passage_flags": {
            hashlib.sha256(b"Support Page\nsupport").hexdigest(): {
                "exact_text_overlap": False,
                "fit_text_first_line_title_prefix": False,
                "near_duplicate": False,
            },
            hashlib.sha256(b"Distractor Page\ndistractor").hexdigest(): {
                "exact_text_overlap": True,
                "fit_text_first_line_title_prefix": True,
                "near_duplicate": True,
            },
        },
        "task_flags": {"2hop__a_b": {"any_candidate_fit_overlap": True}},
        "task_counts": {"tasks": 1, "any_candidate_fit_overlap": 1},
    }

    attach_support_overlap(overlap, inputs)

    flags = overlap["task_flags"]["2hop__a_b"]
    assert flags["any_candidate_fit_overlap"] is True
    assert flags["any_support_fit_overlap"] is False
    assert overlap["task_counts"]["any_support_fit_overlap"] == 0


def test_overlap_audit_returns_candidate_flags_without_support_labels():
    text = "Shared Page\nA concise shared passage with enough five word shingles."
    document_key = hashlib.sha256(text.encode("utf-8")).hexdigest()
    source_row = {
        "id": "2hop__left_right",
        "question": "Which shared page?",
        "paragraphs": [
            {"idx": 0, "title": "Shared Page",
             "paragraph_text": "A concise shared passage with enough five word shingles."},
        ],
    }
    inputs = TransferInputs(
        source_rows=[source_row],
        gold_supports={"2hop__left_right": {0}},
        dataset=None,
        document_keys=(document_key,),
        document_titles=("Shared Page",),
        document_texts=(text,),
        task_document_positions=np.asarray([[0]], dtype=np.int32),
        task_valid_positions=np.asarray([[True]]),
        task_ids=("2hop__left_right",),
        task_hops=(2,),
    )
    fit = CorpusDataset(
        name="scifact",
        revision="fixture",
        chunks=(CorpusChunk("fit", "fit", text),),
        queries={"q": "Unrelated query"},
        qrels={},
        splits={"all": ("q",)},
        source_files={},
    )

    result = audit_fit_overlap(inputs, [fit])

    assert result["task_counts"]["candidate_exact_text_overlap"] == 1
    assert result["task_flags"]["2hop__left_right"]["any_candidate_fit_overlap"]
    assert "any_support_fit_overlap" not in result["task_flags"]["2hop__left_right"]


def test_cluster_bootstrap_is_paired_and_deterministic():
    delta = np.asarray([0.5, -0.5, 1.0, -1.0, 0.8])
    clusters = [[0, 1], [2, 3]]
    result = _cluster_bootstrap_delta(delta, clusters, iterations=200, seed=55)
    replay = _cluster_bootstrap_delta(delta, clusters, iterations=200, seed=55)

    assert result == replay
    assert result["query_macro_delta"] == 0.0
    assert result["cluster_count"] == 2


def test_embedding_manifest_must_match_the_frozen_fit_recipe():
    reference = {
        "metadata": {
            "dataset_embedding_caches": {
                "scifact": {
                    "execution_manifest": {
                        "dataset": {"ordered_document_ids_sha256": "fit"},
                        "model": {"snapshot": "qwen-pinned", "output_width": 1024},
                        "tokenizer_fingerprint": "tokenizer-pinned",
                        "internal_batch_size": 4,
                    }
                }
            }
        }
    }
    live = copy.deepcopy(
        reference["metadata"]["dataset_embedding_caches"]["scifact"]["execution_manifest"]
    )
    live["dataset"] = {"ordered_document_ids_sha256": "musique"}

    validate_embedding_manifest_against_fit(reference, live)

    live["model"]["snapshot"] = "other-model"
    try:
        validate_embedding_manifest_against_fit(reference, live)
    except ValueError as error:
        assert "model" in str(error)
    else:
        raise AssertionError("a different encoder snapshot must be rejected")
