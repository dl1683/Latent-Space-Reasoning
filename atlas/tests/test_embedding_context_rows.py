import pytest
import torch

from atlas.benchmarks.embedding_context_rows import capture_context_rows, paired_rows


def test_capture_uses_complete_orders_and_restores_boundary_identity():
    calls = []

    def forward(*, input_ids, attention_mask):
        assert torch.equal(attention_mask, torch.ones_like(input_ids))
        calls.append(input_ids.tolist()[0])
        x = input_ids.float()
        return torch.stack((x, x.cumsum(dim=1)), dim=-1)

    rows = capture_context_rows(((2, 3), (7,), (11, 13)), forward, max_tokens=5)
    assert calls == [[2, 3, 7, 11, 13], [11, 13, 7, 2, 3]]
    norm = lambda x: torch.nn.functional.normalize(torch.tensor(x, dtype=torch.float32), dim=1)
    torch.testing.assert_close(rows.forward, norm([[3, 5], [7, 12], [13, 36]]))
    torch.testing.assert_close(rows.reverse, norm([[3, 36], [7, 31], [13, 24]]))
    torch.testing.assert_close(rows.merged, torch.nn.functional.normalize(rows.forward + rows.reverse, dim=1))


def test_corpus_cap_and_invalid_records_fail_before_forward():
    def fail(**kwargs):
        pytest.fail("forward must not run")

    for records, cap in [(((1,), (2, 3)), 2), (((1,), ()), 3), (((True,), (2,)), 3), (((1,),), 3)]:
        with pytest.raises(ValueError):
            capture_context_rows(records, fail, max_tokens=cap)


def test_rejects_truncated_or_invalid_model_output():
    for output in [torch.ones(1, 1, 4), torch.zeros(1, 2, 4), torch.full((1, 2, 4), float("nan"))]:
        with pytest.raises(ValueError):
            capture_context_rows(((1,), (2,)), lambda **_: output, max_tokens=2)


def test_matched_center_preserves_new_joint_direction():
    a = torch.tensor([[1., 0., 0.], [0., 1., 0.]])
    b = torch.tensor([[1., 0., 1.], [0., 1., 0.]])
    center, local, joint = paired_rows(a, b)
    torch.testing.assert_close(center, torch.tensor([.5, .5, 0.]))
    assert local[0, 2] == 0 and joint[0, 2] > 0
    torch.testing.assert_close(local[1], joint[1])
    with pytest.raises(ValueError):
        paired_rows(a, b[:, :2])


def test_routes_keep_five_positive_cross_source_destinations_with_stable_ties():
    from atlas.benchmarks.embedding_context_rows import route_slots

    c = torch.tensor([[1., 0.], [1., 0.], [0., 1.], [0., 1.], [0., 1.], [0., 1.], [0., 1.], [0., 1.]])
    j = c.clone()
    j[1:, 0] += 1
    sources = ("a", "a", "b", "c", "d", "e", "f", "g")
    ids, scores = route_slots(c, j, sources)
    assert ids[0].tolist() == [2, 3, 4, 5, 6]
    assert scores[0].tolist() == [1.] * 5
    assert ids[2].tolist() == [8] * 5
    assert not ids.flags.writeable and not scores.flags.writeable
    assert ids.nbytes + scores.nbytes == 30 * len(c)
    control, _ = route_slots(c, j, sources, mode="centered")
    assert control[0].tolist() == [8] * 5
