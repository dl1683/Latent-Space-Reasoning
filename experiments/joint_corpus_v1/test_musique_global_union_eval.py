from __future__ import annotations

import numpy as np
import torch

from experiments.joint_corpus_v1.musique_global_union_eval import (
    CUTOFFS,
    _arm_stats,
    _global_topk,
)


def test_global_topk_uses_stable_global_document_order_for_ties():
    queries = torch.tensor([[1.0, 0.0]])
    documents = torch.zeros((512, 2))
    documents[0] = torch.tensor([1.0, 0.0])
    documents[1] = torch.tensor([1.0, 0.0])

    ranking = _global_topk(queries, documents, top_k=4, batch_size=1)

    assert ranking.tolist() == [[0, 1, 2, 3]]


def test_global_support_metrics_use_equal_cutoffs_and_global_ids():
    dense = np.tile(np.arange(512, dtype=np.int32), (1, 1))
    projected = dense.copy()
    projected[0, 0], projected[0, 1] = 1, 0
    support = np.zeros((1, 512), dtype=np.bool_)
    support[0, 0] = True
    dense_sets = {
        cutoff: [set(dense[0, :cutoff].tolist())]
        for cutoff in CUTOFFS
    }

    summaries, per_task = _arm_stats(projected, support, dense, dense_sets)

    assert summaries["4"]["support_recall_micro"] == 1.0
    assert summaries["4"]["dense_topk_retention_micro"] == 1.0
    assert per_task[1]["support_hits"].tolist() == [0]
    assert summaries["1"]["dense_topk_retention_micro"] == 0.0
