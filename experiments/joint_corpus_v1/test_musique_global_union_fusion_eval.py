from __future__ import annotations

import numpy as np
import pytest

from experiments.joint_corpus_v1.musique_global_union_fusion_eval import _rrf_topk


def test_rrf_rewards_cross_arm_agreement_and_breaks_score_ties_by_document_id():
    dense = np.asarray([[10, 11, 12, 13]], dtype=np.int32)
    projected = np.asarray([[20, 11, 21, 10]], dtype=np.int32)

    fused = _rrf_topk(dense, projected, top_k=4, constant=60)

    assert fused.tolist() == [[11, 10, 20, 12]]


def test_rrf_rejects_nonunique_rank_lists_and_cutoffs_beyond_each_list():
    with pytest.raises(ValueError, match="unique document IDs"):
        _rrf_topk(np.asarray([[1, 1]], dtype=np.int32),
                  np.asarray([[2, 3]], dtype=np.int32), top_k=1)

    with pytest.raises(ValueError, match="invalid RRF"):
        _rrf_topk(np.asarray([[1, 2]], dtype=np.int32),
                  np.asarray([[2, 3]], dtype=np.int32), top_k=3)
